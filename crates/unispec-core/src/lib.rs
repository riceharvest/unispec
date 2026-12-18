pub mod c_api;
pub mod core_1d_s2;
#[cfg(feature = "cuda")]
pub mod cuda_backend;
pub mod ffi;
#[cfg(feature = "levelzero")]
pub mod l0_backend;
#[cfg(feature = "metal")]
pub mod metal_backend;
pub mod online_trainer;
pub mod ring_store;
pub mod runtime;
pub mod shm_ring;
pub mod suffix_tree;
pub mod vocab_trie;
#[cfg(feature = "vulkan")]
pub mod vulkan_backend;

#[cfg(feature = "python")]
pub mod py_bindings;

#[cfg(feature = "python")]
use pyo3::prelude::*;

#[cfg(feature = "python")]
#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    py_bindings::register_module(m)
}
