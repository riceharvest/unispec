use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=cuda/unispec_cuda.cu");
    println!("cargo:rerun-if-changed=cuda/unispec_cuda_train.cu");
    println!("cargo:rerun-if-changed=cuda/unispec_cuda_batch.cu");
    println!("cargo:rerun-if-env-changed=UNISPEC_CUDA_ARCH");
    println!("cargo:rerun-if-changed=vulkan/unispec_vulkan.cpp");
    println!("cargo:rerun-if-changed=vulkan/gemv_w8.comp");
    println!("cargo:rerun-if-changed=vulkan/gemv_f32.comp");
    println!("cargo:rerun-if-changed=vulkan/rmsnorm.comp");
    println!("cargo:rerun-if-changed=vulkan/elem_ops.comp");
    println!("cargo:rerun-if-changed=vulkan/trie_walk.comp");
    println!("cargo:rerun-if-changed=vulkan/byte_walk.comp");
    println!("cargo:rerun-if-changed=l0/unispec_l0.cl");
    println!("cargo:rerun-if-changed=l0/unispec_l0.cpp");
    println!("cargo:rerun-if-changed=metal/unispec_metal.metal");
    println!("cargo:rerun-if-changed=metal/unispec_metal.mm");

    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());

    if env::var("CARGO_FEATURE_CUDA").is_ok() {
        build_cuda(&out_dir);
    }
    if env::var("CARGO_FEATURE_VULKAN").is_ok() {
        build_vulkan(&out_dir);
    }
    if env::var("CARGO_FEATURE_LEVELZERO").is_ok() {
        build_levelzero(&out_dir);
    }
    if env::var("CARGO_FEATURE_METAL").is_ok()
        && env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos")
    {
        build_metal(&out_dir);
    }
}

fn build_cuda(out_dir: &PathBuf) {
    let obj_path = out_dir.join("unispec_cuda.o");
    let train_obj_path = out_dir.join("unispec_cuda_train.o");
    let batch_obj_path = out_dir.join("unispec_cuda_batch.o");
    let lib_path = out_dir.join("libunispec_cuda.a");

    let arch = env::var("UNISPEC_CUDA_ARCH").unwrap_or_else(|_| "sm_86".to_string());
    let nvcc = env::var("NVCC").unwrap_or_else(|_| {
        if PathBuf::from("/usr/local/cuda/bin/nvcc").exists() {
            "/usr/local/cuda/bin/nvcc".to_string()
        } else {
            "nvcc".to_string()
        }
    });

    for (src, dst) in [
        ("cuda/unispec_cuda.cu", &obj_path),
        ("cuda/unispec_cuda_train.cu", &train_obj_path),
        ("cuda/unispec_cuda_batch.cu", &batch_obj_path),
    ] {
        let status = Command::new(&nvcc)
            .args([
                "-O3",
                "-std=c++17",
                "--compiler-options",
                "-fPIC",
                &format!("-arch={}", arch),
                "-c",
                src,
                "-o",
                dst.to_str().unwrap(),
            ])
            .status()
            .expect("failed to invoke nvcc (is CUDA toolkit installed?)");
        assert!(status.success(), "nvcc failed compiling {}", src);
    }

    let ar_status = Command::new("ar")
        .args([
            "crus",
            lib_path.to_str().unwrap(),
            obj_path.to_str().unwrap(),
            train_obj_path.to_str().unwrap(),
            batch_obj_path.to_str().unwrap(),
        ])
        .status()
        .expect("failed to invoke ar");
    assert!(ar_status.success(), "ar failed creating libunispec_cuda.a");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-search=native=/usr/local/cuda/lib64");
    println!("cargo:rustc-link-search=native=/usr/lib/x86_64-linux-gnu");
    println!("cargo:rustc-link-lib=static=unispec_cuda");
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-lib=dylib=cublas");
    println!("cargo:rustc-link-lib=dylib=stdc++");
}

fn compile_spv(src: &str, dst: &PathBuf) {
    if let Ok(st) = Command::new("glslc")
        .args(["--target-env=vulkan1.1", "-O", src, "-o", dst.to_str().unwrap()])
        .status()
    {
        if st.success() {
            return;
        }
    }
    let st = Command::new("glslangValidator")
        .args(["-V", "--target-env", "vulkan1.1", src, "-o", dst.to_str().unwrap()])
        .status()
        .expect("neither glslc nor glslangValidator found for --features vulkan");
    assert!(st.success(), "SPIR-V shader compilation failed for {}", src);
}

fn build_vulkan(out_dir: &PathBuf) {
    let shaders = [
        ("vulkan/gemv_w8.comp", "SPV_GEMV_W8"),
        ("vulkan/gemv_f32.comp", "SPV_GEMV_F32"),
        ("vulkan/rmsnorm.comp", "SPV_RMSNORM"),
        ("vulkan/elem_ops.comp", "SPV_ELEM_OPS"),
        ("vulkan/trie_walk.comp", "SPV_TRIE_WALK"),
        ("vulkan/byte_walk.comp", "SPV_BYTE_WALK"),
    ];
    let mut hdr = String::from("#pragma once\n#include <cstdint>\n");
    for (src, sym) in shaders {
        let spv_path = out_dir.join(format!("{}.spv", sym));
        compile_spv(src, &spv_path);
        let bytes = fs::read(&spv_path).expect("failed reading compiled SPIR-V");
        assert!(bytes.len() % 4 == 0);
        hdr.push_str(&format!("static const uint32_t {}[] = {{\n", sym));
        for (i, chunk) in bytes.chunks_exact(4).enumerate() {
            let w = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            if i % 8 == 0 {
                hdr.push_str("  ");
            }
            hdr.push_str(&format!("0x{:08x}u,", w));
            if i % 8 == 7 {
                hdr.push('\n');
            }
        }
        hdr.push_str("\n};\n");
    }
    fs::write(out_dir.join("unispec_vk_spv.h"), hdr).expect("failed writing unispec_vk_spv.h");

    let obj_path = out_dir.join("unispec_vulkan.o");
    let lib_path = out_dir.join("libunispec_vulkan.a");
    let cxx = env::var("CXX").unwrap_or_else(|_| "c++".to_string());
    let status = Command::new(&cxx)
        .args([
            "-O3",
            "-std=c++17",
            "-fPIC",
            &format!("-I{}", out_dir.display()),
            "-c",
            "vulkan/unispec_vulkan.cpp",
            "-o",
            obj_path.to_str().unwrap(),
        ])
        .status()
        .expect("failed to invoke C++ compiler for unispec_vulkan.cpp");
    assert!(status.success(), "C++ compilation failed for unispec_vulkan.cpp");

    let ar_status = Command::new("ar")
        .args(["crus", lib_path.to_str().unwrap(), obj_path.to_str().unwrap()])
        .status()
        .expect("failed to invoke ar");
    assert!(ar_status.success(), "ar failed creating libunispec_vulkan.a");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=unispec_vulkan");
    println!("cargo:rustc-link-lib=dylib=vulkan");
    println!("cargo:rustc-link-lib=dylib=stdc++");
}

fn build_levelzero(out_dir: &PathBuf) {
    let status = Command::new("ocloc")
        .args([
            "compile",
            "-file",
            "l0/unispec_l0.cl",
            "-spv_only",
            "-output",
            "unispec_l0",
            "-out_dir",
            out_dir.to_str().unwrap(),
        ])
        .status()
        .expect("failed to invoke ocloc for --features levelzero");
    assert!(status.success(), "ocloc failed compiling l0/unispec_l0.cl");

    let spv_path = if out_dir.join("unispec_l0_.spv").exists() {
        out_dir.join("unispec_l0_.spv")
    } else {
        out_dir.join("unispec_l0.spv")
    };
    let bytes = fs::read(&spv_path).expect("failed reading compiled Level-Zero SPIR-V");
    assert!(bytes.len() % 4 == 0);
    let mut hdr = String::from("#pragma once\n#include <cstdint>\nstatic const uint32_t SPV_UNISPEC_L0[] = {\n");
    for (i, chunk) in bytes.chunks_exact(4).enumerate() {
        let w = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        if i % 8 == 0 {
            hdr.push_str("  ");
        }
        hdr.push_str(&format!("0x{:08x}u,", w));
        if i % 8 == 7 {
            hdr.push('\n');
        }
    }
    hdr.push_str("\n};\n");
    fs::write(out_dir.join("unispec_l0_spv.h"), hdr).expect("failed writing unispec_l0_spv.h");

    let obj_path = out_dir.join("unispec_l0.o");
    let lib_path = out_dir.join("libunispec_l0.a");
    let cxx = env::var("CXX").unwrap_or_else(|_| "c++".to_string());
    let cstatus = Command::new(&cxx)
        .args([
            "-O3",
            "-std=c++17",
            "-fPIC",
            &format!("-I{}", out_dir.display()),
            "-c",
            "l0/unispec_l0.cpp",
            "-o",
            obj_path.to_str().unwrap(),
        ])
        .status()
        .expect("failed to invoke C++ compiler for unispec_l0.cpp");
    assert!(cstatus.success(), "C++ compilation failed for unispec_l0.cpp");

    let ar_status = Command::new("ar")
        .args(["crus", lib_path.to_str().unwrap(), obj_path.to_str().unwrap()])
        .status()
        .expect("failed to invoke ar");
    assert!(ar_status.success(), "ar failed creating libunispec_l0.a");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=unispec_l0");
    println!("cargo:rustc-link-lib=dylib=ze_loader");
    println!("cargo:rustc-link-lib=dylib=stdc++");
}

fn build_metal(out_dir: &PathBuf) {
    let msl = fs::read_to_string("metal/unispec_metal.metal").expect("read unispec_metal.metal");
    let hdr = format!(
        "#pragma once\nstatic const char* UNISPEC_METAL_SHADER_SRC = R\"UNISPEC_MSL(\n{}\n)UNISPEC_MSL\";\n",
        msl
    );
    fs::write(out_dir.join("unispec_metal_src.h"), hdr).expect("write unispec_metal_src.h");

    let obj_path = out_dir.join("unispec_metal.o");
    let lib_path = out_dir.join("libunispec_metal.a");
    let status = Command::new("clang++")
        .args([
            "-O3",
            "-std=c++17",
            "-fobjc-arc",
            "-fPIC",
            &format!("-I{}", out_dir.display()),
            "-c",
            "metal/unispec_metal.mm",
            "-o",
            obj_path.to_str().unwrap(),
        ])
        .status()
        .expect("failed to invoke clang++ for unispec_metal.mm");
    assert!(status.success(), "clang++ failed compiling unispec_metal.mm");

    let ar_status = Command::new("ar")
        .args(["crus", lib_path.to_str().unwrap(), obj_path.to_str().unwrap()])
        .status()
        .expect("failed to invoke ar");
    assert!(ar_status.success(), "ar failed creating libunispec_metal.a");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=unispec_metal");
    println!("cargo:rustc-link-lib=framework=Metal");
    println!("cargo:rustc-link-lib=framework=Foundation");
    println!("cargo:rustc-link-lib=dylib=c++");
}
