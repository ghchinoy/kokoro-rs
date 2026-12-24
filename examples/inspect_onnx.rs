use anyhow::Result;
use ort::session::Session;
use std::path::PathBuf;

fn resolve_model_path() -> PathBuf {
    if let Some(arg) = std::env::args().nth(1) {
        return PathBuf::from(arg);
    }
    if let Ok(model_dir) = std::env::var("KOKORO_MODEL_DIR") {
        return PathBuf::from(model_dir).join("model.onnx");
    }
    if let Ok(data_home) = std::env::var("XDG_DATA_HOME") {
        return PathBuf::from(data_home)
            .join("kokoro")
            .join("models")
            .join("v1.0")
            .join("model.onnx");
    }
    if let Some(base_dirs) = directories::BaseDirs::new() {
        return base_dirs
            .home_dir()
            .join(".local")
            .join("share")
            .join("kokoro")
            .join("models")
            .join("v1.0")
            .join("model.onnx");
    }
    PathBuf::from("model.onnx")
}

fn main() -> Result<()> {
    let env = ort::init().with_name("kokoro").build()?;

    let path = resolve_model_path();
    let session = Session::builder(&env)?.commit_from_file(&path)?;

    for input in session.inputs() {
        println!("Input: {:?}", input);
    }

    Ok(())
}
