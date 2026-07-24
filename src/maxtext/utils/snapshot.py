"""Manages asynchronous backups of JAX array states to pinned host memory."""

import contextlib
import logging
import threading
from typing import Any

import jax
from jax.sharding import Mesh, NamedSharding, PartitionSpec
import numpy as np
from orbax.checkpoint.experimental.v1._src.training.pathways.snapshotter import Snapshotter as BaseSnapshotter

_logger = logging.getLogger(__name__)

_identity_jit = jax.jit(lambda x: x)
_original_block_until_ready = jax.block_until_ready
_thread_local = threading.local()

def shard_single_device_arrays(pytree: Any) -> Any:
  """Converts single device arrays in a PyTree to NamedSharding fully replicated on the global mesh."""
  import jax
  from jax.sharding import NamedSharding, PartitionSpec, Mesh
  from jax.core import ShapedArray

  # 1. Find the global mesh by looking at the first Array with NamedSharding
  global_mesh = None
  for leaf in jax.tree.leaves(pytree):
    if isinstance(leaf, (jax.Array, ShapedArray)):
      try:
          sharding = leaf.sharding
      except BaseException:
          sharding = None
      if sharding is not None and isinstance(sharding, NamedSharding):
        global_mesh = sharding.mesh
        break
        
  if global_mesh is None:
    return pytree # No NamedSharding found to infer the global mesh
    
  new_sharding = NamedSharding(global_mesh, PartitionSpec())

  def _ensure_mesh_sharding(x: Any) -> Any:
    if isinstance(x, (jax.Array, ShapedArray, jax.ShapeDtypeStruct)):
      try:
          sharding = x.sharding
      except BaseException:
          sharding = None
      if sharding is not None and not isinstance(sharding, NamedSharding):
        if isinstance(x, jax.Array):
            return jax.device_put(x, new_sharding)
        else:
            return jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=new_sharding)
    return x

  return jax.tree.map(_ensure_mesh_sharding, pytree)


def _custom_block_until_ready(x: Any) -> Any:
  """Thread-local override calling identity_jit(x).block_until_ready() during load."""
  try:
      use_identity = _thread_local.use_identity_jit
  except BaseException:
      use_identity = False

  if use_identity:
    try:
      return _identity_jit(x).block_until_ready()
    except Exception:
      return _original_block_until_ready(x)
  return _original_block_until_ready(x)


# Install thread-safe wrapper once at module import
jax.block_until_ready = _custom_block_until_ready


@contextlib.contextmanager
def _identity_jit_block_until_ready_context():
  """Context manager enabling thread-local identity_jit for block_until_ready."""
  _thread_local.use_identity_jit = True
  try:
    yield
  finally:
    _thread_local.use_identity_jit = False


class Snapshotter(BaseSnapshotter):
  """Extends Orbax Snapshotter using thread-safe identity_jit during load and supports non-uniform meshes."""

  def save(self, step: int, state: Any, **kwargs) -> bool:
    """Saves state after ensuring all single device arrays are sharded onto one-device-per-live-slice mesh."""
    import jax
    def is_prng_key(arr):
      return type(arr).__name__ == 'PRNGKeyArray'
    def unwrap_prng(arr):
      return jax.random.key_data(arr) if is_prng_key(arr) else arr

    state = jax.tree.map(unwrap_prng, state)
    state = shard_single_device_arrays(state)
    return super().save(step, state, **kwargs)

  def load(self, abstract_state: Any, *, reset_snapshot_state: bool = True) -> Any:
    import jax
    from pathwaysutils.experimental import concatenate_by_mesh_axis, split_by_mesh_axis

    original_abstract_state = abstract_state

    def is_prng_key(arr):
      return type(arr).__name__ == 'PRNGKeyArray'

    def unwrap_prng(arr):
      return jax.random.key_data(arr) if is_prng_key(arr) else arr

    abstract_state = jax.tree.map(unwrap_prng, abstract_state)
    abstract_state = shard_single_device_arrays(abstract_state)

    with self._lock:
      if self._latest_snapshot is None:
        raise RuntimeError("No snapshots available to restore from.")
      pinned_state, step = self._latest_snapshot

    pinned_state = jax.tree.map(unwrap_prng, pinned_state)

    def is_replica_active(arr, idx):
      try:
        jax.block_until_ready(arr)
        return True
      except BaseException as e:
        print(f"DEBUG: Replica {idx} failed block_until_ready with: {e}", flush=True)
        return False

    def get_active_pytree(x):
      mesh_axis_name = x.sharding.mesh.axis_names[self.replica_axis_index]
      all_replicas = split_by_mesh_axis.split_by_mesh_axis(x, mesh_axis_name)
      active_replicas = []
      for i, replica in enumerate(all_replicas):
        if is_replica_active(replica, i):
          active_replicas.append(replica)
      if not active_replicas:
        raise RuntimeError("No active replicas found.")
      return concatenate_by_mesh_axis.concatenate_by_mesh_axis(active_replicas, mesh_axis_name)

    with _identity_jit_block_until_ready_context():
      pinned_state_for_map = pinned_state
      popped_keys = {}
      if isinstance(pinned_state, dict) and isinstance(abstract_state, dict):
        pinned_state_for_map = {}
        for k in pinned_state.keys():
          if k in abstract_state:
            pinned_state_for_map[k] = pinned_state[k]
          else:
            popped_keys[k] = pinned_state[k]

      def _process_array(kp, x):
        if not isinstance(x, jax.Array):
            return x
        spec = x.sharding.spec
        replica_axis = x.sharding.mesh.axis_names[self.replica_axis_index]
        if replica_axis not in spec:
            for shard in x.addressable_shards:
                try:
                    jax.block_until_ready(shard.data)
                    return shard.data
                except Exception:
                    pass
            raise RuntimeError("No live shards found for fully replicated array!")
        return get_active_pytree(x)

      active_state = jax.tree_util.tree_map_with_path(
          _process_array,
          pinned_state_for_map,
      )

      def _device_put_pinned(x, abs_x):
        if isinstance(x, jax.Array):
          try:
              sharding = abs_x.sharding
              sharding = sharding.with_memory_kind("pinned_host")
              return jax.device_put(x, sharding)
          except BaseException:
              pass
        return x

      host_target_state = jax.tree.map(_device_put_pinned, active_state, abstract_state)

      def _device_put_to_device(x, abs_x):
        if isinstance(x, jax.Array):
          try:
              sharding = abs_x.sharding
              sharding = sharding.with_memory_kind(None)
              return jax.device_put(x, sharding)
          except BaseException:
              pass
        return x

      restored_state = jax.tree.map(_device_put_to_device, host_target_state, abstract_state)
      
      # DEBUG: Pinpoint which array throws DATA_LOSS
      leaves, _ = jax.tree_util.tree_flatten_with_path(restored_state)
      for path, leaf in leaves:
        if isinstance(leaf, jax.Array):
          try:
            jax.block_until_ready(leaf)
          except Exception as e:
            print(f"DEBUG: Array at path {path} threw error: {e}", flush=True)
            print(f"DEBUG: Leaf sharding: {getattr(leaf, 'sharding', None)}", flush=True)
            
      jax.block_until_ready(restored_state)
      
    def rewrap_prng(restored_x, orig_abs_x):
      import jax.random
      if is_prng_key(orig_abs_x):
        return jax.random.wrap_key_data(restored_x, dtype=orig_abs_x.dtype)
      return restored_x

    restored_state = jax.tree.map(rewrap_prng, restored_state, original_abstract_state)

    if popped_keys and isinstance(restored_state, dict):
      for k, v in popped_keys.items():
        restored_state[k] = v

    if reset_snapshot_state:
      with self._lock:
        self._latest_snapshot = (host_target_state, step)

    return restored_state

  def join(self) -> None:
    self._queue.join()
