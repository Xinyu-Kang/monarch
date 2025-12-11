/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

/// A companion to the `torch-sys` crate that provides bindings for
/// CUDA-specific functionality from libtorch. This crate is separated out to
/// make it easier for clients who want to avoid compiling CUDA code.
///
/// The same safety logic described in the `torch-sys` crate applies here.
#[cfg(not(use_rocm))]
mod bridge;
#[cfg(not(use_rocm))]
pub mod cuda;
#[cfg(not(use_rocm))]
pub mod nccl;

// When building with USE_ROCM=1, provide minimal stubs so dependent crates
// compile, but signal that CUDA/NCCL functionality is unavailable.
#[cfg(use_rocm)]
pub mod cuda {
    use std::time::Duration;

    use thiserror::Error;
    use torch_sys2::CudaDevice;

    #[derive(Debug, Error)]
    pub enum CudaError {
        #[error("CUDA is not available in USE_ROCM build")]
        NotAvailable,
    }

    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct Stream;

    impl Stream {
        pub fn new() -> Self {
            Stream
        }

        pub fn new_with_device(_device: CudaDevice) -> Self {
            Stream
        }

        pub fn get_current_stream() -> Self {
            Stream
        }

        pub fn get_current_stream_on_device(_device: CudaDevice) -> Self {
            Stream
        }

        pub fn set_current_stream(_stream: &Stream) {}

        pub fn wait_event(&self, _event: &mut Event) {}

        pub fn wait_stream(&self, _stream: &Stream) {}

        pub fn record_event(&self, event: Option<Event>) -> Event {
            event.unwrap_or_else(Event::new)
        }

        pub fn query(&self) -> bool {
            false
        }

        pub fn synchronize(&self) {}

        pub fn stream(&self) -> usize {
            0
        }
    }

    #[derive(Debug, Clone)]
    pub struct Event;

    impl Event {
        pub fn new() -> Self {
            Event
        }

        pub fn record(&mut self, _stream: Option<&Stream>) {}

        pub fn wait(&mut self, _stream: Option<&Stream>) {}

        pub fn elapsed_time(&self, _other: &Event) -> Result<Duration, CudaError> {
            Err(CudaError::NotAvailable)
        }

        pub fn synchronize(&self) -> Result<(), CudaError> {
            Err(CudaError::NotAvailable)
        }
    }

    pub fn set_device(_device: CudaDevice) -> Result<(), CudaError> {
        Err(CudaError::NotAvailable)
    }
}

#[cfg(use_rocm)]
pub mod nccl {
    use std::marker::PhantomData;

    use serde::de::Visitor;
    use serde::ser::SerializeSeq;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};
    use thiserror::Error;
    use torch_sys2::{CudaDevice, DeviceType, ScalarType, Tensor, TensorCell};

    use crate::cuda::{CudaError, Stream};

    #[derive(Debug, Error)]
    pub enum RawNcclError {
        #[error("NCCL is not available in USE_ROCM build")]
        Unavailable,
        #[error("invalid argument")]
        InvalidArgument,
        #[error("invalid usage")]
        InvalidUsage,
    }

    #[derive(Debug, Error)]
    pub enum NcclError {
        #[error("NCCL-level error: {0:?}")]
        NcclError(#[from] RawNcclError),
        #[error("CUDA-level error: {0:?}")]
        CudaError(#[from] CudaError),
        #[error("invalid NCCL data type: {0:#?}")]
        InvalidDataType(ScalarType),
        #[error("tensor must be on CUDA device, got: {0:?}")]
        InvalidDevice(DeviceType),
        #[error("float8 reductions are not supported in ROCm stub")]
        Float8Reduction,
        #[error("operation unsupported in ROCm build")]
        Unsupported,
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum NcclStatus {
        Success,
        InProgress,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct NcclConfig {
        pub blocking: bool,
        pub cga_cluster_size: u8,
        pub min_ctas: u8,
        pub max_ctas: u8,
        pub net_name: Option<String>,
        pub split_share: bool,
    }

    impl Default for NcclConfig {
        fn default() -> Self {
            NcclConfig {
                blocking: true,
                cga_cluster_size: 4,
                min_ctas: 1,
                max_ctas: 32,
                net_name: None,
                split_share: false,
            }
        }
    }

    pub enum DataType {
        Float,
        Half,
        BFloat16,
        Int,
        Uint8,
        Int8,
        Int64,
        Float16,
        Float32,
        Float64,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub enum ReduceOp {
        Sum,
        Prod,
        Max,
        Min,
        Avg,
    }

    #[derive(Debug)]
    pub struct NcclGroupTicket {
        _phantom: PhantomData<*const ()>,
    }

    pub fn group_start() -> Result<NcclGroupTicket, NcclError> {
        Err(NcclError::Unsupported)
    }

    pub fn group_end(_ticket: NcclGroupTicket) -> Result<(), NcclError> {
        Err(NcclError::Unsupported)
    }

    #[derive(Debug, Clone)]
    pub struct UniqueId {
        pub internal: [i8; 128],
    }

    impl UniqueId {
        pub fn new() -> Result<Self, RawNcclError> {
            Ok(UniqueId { internal: [0; 128] })
        }
    }

    impl Serialize for UniqueId {
        fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
        where
            S: Serializer,
        {
            let mut seq = serializer.serialize_seq(Some(128))?;
            for elem in &self.internal {
                seq.serialize_element(elem)?;
            }
            seq.end()
        }
    }

    impl<'de> Deserialize<'de> for UniqueId {
        fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
        where
            D: Deserializer<'de>,
        {
            struct IdVisitor;
            impl<'de> Visitor<'de> for IdVisitor {
                type Value = UniqueId;
                fn expecting(&self, fmt: &mut std::fmt::Formatter) -> std::fmt::Result {
                    fmt.write_str("an array of 128 i8 values")
                }

                fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
                where
                    A: serde::de::SeqAccess<'de>,
                {
                    let mut buf = [0i8; 128];
                    for i in 0..128 {
                        buf[i] = seq
                            .next_element()?
                            .ok_or_else(|| serde::de::Error::invalid_length(i, &self))?;
                    }
                    Ok(UniqueId { internal: buf })
                }
            }
            deserializer.deserialize_seq(IdVisitor)
        }
    }

    #[derive(Debug)]
    pub struct Communicator;

    impl Communicator {
        pub fn new(
            _device: CudaDevice,
            _world_size: i32,
            _unique_id: UniqueId,
            _rank: i32,
        ) -> Result<Self, NcclError> {
            Err(NcclError::Unsupported)
        }

        pub fn split_all(&self, _config: Option<NcclConfig>) -> Result<Self, NcclError> {
            Err(NcclError::Unsupported)
        }

        pub fn split_from(
            &self,
            _ranks: Vec<i32>,
            _config: Option<NcclConfig>,
        ) -> Result<Option<Self>, NcclError> {
            Err(NcclError::Unsupported)
        }

        pub fn all_reduce(
            &mut self,
            _tensor: &TensorCell,
            _reduce_op: ReduceOp,
            _stream: &Stream,
        ) -> Result<NcclStatus, NcclError> {
            Err(NcclError::Unsupported)
        }

        pub fn broadcast(
            &mut self,
            _tensor: &TensorCell,
            _root: i32,
            _stream: &Stream,
        ) -> Result<NcclStatus, NcclError> {
            Err(NcclError::Unsupported)
        }

        pub fn reduce(
            &mut self,
            _tensor: &TensorCell,
            _reduce_op: ReduceOp,
            _root: i32,
            _stream: &Stream,
        ) -> Result<NcclStatus, NcclError> {
            Err(NcclError::Unsupported)
        }

        pub fn all_gather(
            &mut self,
            _output: &[TensorCell],
            _input: &TensorCell,
            _stream: &Stream,
        ) -> Result<NcclStatus, NcclError> {
            Err(NcclError::Unsupported)
        }

        pub fn all_gather_into_tensor(
            &mut self,
            _output: &TensorCell,
            _input: &TensorCell,
            _stream: &Stream,
        ) -> Result<NcclStatus, NcclError> {
            Err(NcclError::Unsupported)
        }

        pub fn reduce_scatter_tensor(
            &mut self,
            _output: &TensorCell,
            _input: &TensorCell,
            _reduce_op: ReduceOp,
            _stream: &Stream,
        ) -> Result<NcclStatus, NcclError> {
            Err(NcclError::Unsupported)
        }

        pub fn send(
            &mut self,
            _tensor: &TensorCell,
            _rank: i32,
            _stream: &Stream,
        ) -> Result<NcclStatus, NcclError> {
            Err(NcclError::Unsupported)
        }

        pub fn recv(
            &mut self,
            _tensor: &TensorCell,
            _rank: i32,
            _stream: &Stream,
        ) -> Result<NcclStatus, NcclError> {
            Err(NcclError::Unsupported)
        }

        pub fn all_to_all_single(
            &mut self,
            _output: &TensorCell,
            _input: &TensorCell,
            _stream: &Stream,
        ) -> Result<NcclStatus, NcclError> {
            Err(NcclError::Unsupported)
        }

        pub fn barrier(&mut self, _stream: &Stream) -> Result<NcclStatus, NcclError> {
            Err(NcclError::Unsupported)
        }
    }
}
