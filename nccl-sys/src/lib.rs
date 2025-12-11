/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#[cfg(not(use_rocm))]
mod real_nccl {
    use cxx::type_id;
    use cxx::ExternType;

    /// SAFETY: bindings
    unsafe impl ExternType for CUstream_st {
        type Id = type_id!("CUstream_st");
        type Kind = cxx::kind::Opaque;
    }

    /// SAFETY: bindings
    /// Trivial because this is POD struct
    unsafe impl ExternType for ncclConfig_t {
        type Id = type_id!("ncclConfig_t");
        type Kind = cxx::kind::Trivial;
    }

    /// SAFETY: bindings
    unsafe impl ExternType for ncclComm {
        type Id = type_id!("ncclComm");
        type Kind = cxx::kind::Opaque;
    }

    // When building with cargo, this is actually the lib.rs file for a crate.
    // Include the generated bindings.rs and suppress lints.
    #[allow(non_camel_case_types)]
    #[allow(non_upper_case_globals)]
    #[allow(non_snake_case)]
    mod inner {
        use serde::ser::SerializeSeq;
        use serde::Deserialize;
        use serde::Deserializer;
        use serde::Serialize;
        use serde::Serializer;
        #[cfg(cargo)]
        include!(concat!(env!("OUT_DIR"), "/bindings.rs"));

        // This type is manually defined instead of generated because we want to dervice
        // Serialize/Deserialize on it.
        #[repr(C)]
        #[derive(Debug, Copy, Clone, Serialize, Deserialize)]
        pub struct ncclUniqueId {
            // Custom serializer required, as serde does not provide a built-in
            // implementation of serialization for large arrays.
            #[serde(
                serialize_with = "serialize_array",
                deserialize_with = "deserialize_array"
            )]
            pub internal: [::std::os::raw::c_char; 128usize],
        }

        fn deserialize_array<'de, D>(
            deserializer: D,
        ) -> Result<[::std::os::raw::c_char; 128], D::Error>
        where
            D: Deserializer<'de>,
        {
            let vec: Vec<::std::os::raw::c_char> = Deserialize::deserialize(deserializer)?;
            vec.try_into().map_err(|v: Vec<::std::os::raw::c_char>| {
                serde::de::Error::invalid_length(v.len(), &"expected an array of length 128")
            })
        }

        fn serialize_array<S>(
            array: &[::std::os::raw::c_char; 128],
            serializer: S,
        ) -> Result<S::Ok, S::Error>
        where
            S: Serializer,
        {
            let mut seq = serializer.serialize_seq(Some(128))?;
            for element in array {
                seq.serialize_element(element)?;
            }
            seq.end()
        }
    }

    pub use inner::*;

    #[cfg(test)]
    mod tests {
        use std::mem::MaybeUninit;

        use super::*;

        #[test]
        fn sanity() {
            // SAFETY: testing bindings
            unsafe {
                let mut version = MaybeUninit::<i32>::uninit();
                let result = ncclGetVersion(version.as_mut_ptr());
                assert_eq!(result.0, 0);
            }
        }
    }
}

#[cfg(not(use_rocm))]
pub use real_nccl::*;

#[cfg(use_rocm)]
#[allow(non_camel_case_types)]
#[allow(non_upper_case_globals)]
#[allow(non_snake_case)]
mod rocm_stub {
    use serde::de::Visitor;
    use serde::ser::SerializeSeq;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    // Minimal placeholder types so the crate compiles when NCCL is skipped.
    pub enum CUstream_st {}
    pub struct ncclConfig_t;
    pub struct ncclComm;

    #[repr(C)]
    #[derive(Debug, Copy, Clone)]
    pub struct ncclUniqueId {
        pub internal: [::std::os::raw::c_char; 128usize],
    }

    impl Serialize for ncclUniqueId {
        fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
        where
            S: Serializer,
        {
            let mut seq = serializer.serialize_seq(Some(128))?;
            for element in &self.internal {
                seq.serialize_element(element)?;
            }
            seq.end()
        }
    }

    impl<'de> Deserialize<'de> for ncclUniqueId {
        fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
        where
            D: Deserializer<'de>,
        {
            struct IdVisitor;
            impl<'de> Visitor<'de> for IdVisitor {
                type Value = ncclUniqueId;

                fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
                    formatter.write_str("an array of 128 i8 values")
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
                    Ok(ncclUniqueId { internal: buf })
                }
            }
            deserializer.deserialize_seq(IdVisitor)
        }
    }
}

#[cfg(use_rocm)]
pub use rocm_stub::*;
