//! Capture the engine git revision and dirty bit at compile time for training provenance receipts.

use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=HANZO_ENGINE_COMMIT");

    let manifest_dir = std::env::var("CARGO_MANIFEST_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("."));
    let workspace_root = manifest_dir
        .parent()
        .filter(|p| p.join("Cargo.toml").is_file())
        .map(Path::to_path_buf)
        .unwrap_or_else(|| manifest_dir.clone());

    let run_git = |args: &[&str]| -> Option<String> {
        Command::new("git")
            .args(args)
            .current_dir(&workspace_root)
            .output()
            .ok()
            .filter(|output| output.status.success())
            .and_then(|output| String::from_utf8(output.stdout).ok())
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
    };

    let commit = run_git(&["rev-parse", "HEAD"])
        .or_else(|| {
            std::env::var("HANZO_ENGINE_COMMIT")
                .ok()
                .map(|v| v.trim().to_string())
                .filter(|v| !v.is_empty())
        })
        .unwrap_or_else(|| "unknown".to_string());

    let git_dirty = match Command::new("git")
        .args(["status", "--porcelain", "--untracked-files=no"])
        .current_dir(&workspace_root)
        .output()
        .ok()
        .filter(|output| output.status.success())
        .map(|output| String::from_utf8_lossy(&output.stdout).into_owned())
    {
        Some(changes) if changes.trim().is_empty() => "false",
        Some(_) => "true",
        None => "unknown",
    };

    println!("cargo:rustc-env=HANZO_ENGINE_BUILD_GIT_SHA={commit}");
    println!("cargo:rustc-env=HANZO_ENGINE_BUILD_GIT_DIRTY={git_dirty}");

    if let Some(gd) = run_git(&["rev-parse", "--git-dir"]) {
        let p = PathBuf::from(&gd);
        let gd_path = if p.is_absolute() {
            p
        } else {
            workspace_root.join(p)
        };
        let head = gd_path.join("HEAD");
        if head.is_file() {
            println!("cargo:rerun-if-changed={}", head.display());
        }
    }
}
