mod api;
mod domain;
mod error;
mod inference;
mod metrics;
mod thermal;

use std::{net::SocketAddr, path::PathBuf};

use axum::{
    Router,
    extract::DefaultBodyLimit,
    routing::{get, post},
};
use clap::Parser;
use tokio::net::TcpListener;
use tracing_subscriber::EnvFilter;

use crate::inference::pool::AlprPool;

#[derive(Parser, Debug)]
#[command(
    name = "rust_tokio_alpr_server",
    about = "Multi-threaded Tokio ALPR server for Intel N100/N150"
)]
struct Args {
    #[arg(long, env = "ALPR_BIND", default_value = "0.0.0.0:8080")]
    bind: SocketAddr,
    #[arg(
        long,
        env = "ALPR_POSE_MODEL",
        default_value = "models/yolo26n_pose_v22_448_a16w8.onnx"
    )]
    pose_model: PathBuf,
    #[arg(
        long,
        env = "ALPR_OCR_MODEL",
        default_value = "models/cct_xs_v22_gab_144x72_a16w8.onnx"
    )]
    ocr_model: PathBuf,
    /// Number of concurrent ONNX worker sessions (N100/N150: 2 workers x 2 intra_threads = 4 cores).
    #[arg(long, env = "ALPR_WORKERS", default_value_t = 2)]
    workers: usize,
    /// ONNX Runtime intra-op CPU threads per worker session.
    #[arg(long, env = "ALPR_INTRA_THREADS", default_value_t = 2)]
    intra_threads: usize,
    #[arg(long, env = "ALPR_DET_CONF", default_value_t = 0.25)]
    det_conf: f32,
    /// Pin blocking worker threads to the highest-index (big) CPU cores on heterogeneous ARM SoCs.
    #[arg(long, env = "ALPR_PIN_BIG_CORES", default_value_t = false)]
    pin_big_cores: bool,
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();
    tokio::select! { _ = ctrl_c => {}, _ = terminate => {} }
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .init();

    let args = Args::parse();
    let pool = AlprPool::new(
        &args.pose_model,
        &args.ocr_model,
        args.workers,
        args.intra_threads,
        args.det_conf,
        args.pin_big_cores,
    )?;
    tracing::info!(
        "ALPR pool ready: workers={}, intra_threads={}, pose={:?}, ocr={:?}",
        pool.pool_size,
        pool.intra_threads,
        pool.pose_hw,
        pool.ocr_wh
    );

    let app = Router::new()
        .route("/health", get(api::routes::health))
        .route("/metrics", get(api::routes::metrics))
        .route("/recognize", post(api::routes::recognize))
        .route("/stream/frame", post(api::routes::stream_frame))
        .layer(DefaultBodyLimit::max(16 * 1024 * 1024))
        .with_state(pool);

    let listener = TcpListener::bind(args.bind).await?;
    tracing::info!("Listening on http://{}", args.bind);
    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await?;
    Ok(())
}
