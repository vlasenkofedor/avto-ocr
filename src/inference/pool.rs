use std::{path::Path, sync::{Arc, Mutex}};

use image::RgbImage;
use tokio::sync::Semaphore;

use crate::{
    domain::types::RecognizeResponse,
    error::AlprError,
    inference::engine::AlprWorker,
};

#[derive(Clone)]
pub struct AlprPool {
    sem: Arc<Semaphore>,
    workers: Arc<Mutex<Vec<AlprWorker>>>,
    pub pool_size: usize,
    pub intra_threads: usize,
    pub pose_hw: (usize, usize),
    pub ocr_wh: (usize, usize),
}

impl AlprPool {
    pub fn new(
        pose_path: &Path,
        ocr_path: &Path,
        pool_size: usize,
        intra_threads: usize,
        det_conf: f32,
    ) -> Result<Self, AlprError> {
        let n = pool_size.max(1);
        let env = ort::init()
            .with_name("avto_alpr")
            .build()
            .map_err(|e| AlprError::Inference(e.to_string()))?;
        let mut workers = Vec::with_capacity(n);
        for _ in 0..n {
            workers.push(AlprWorker::new(&env, pose_path, ocr_path, intra_threads.max(1), det_conf)?);
        }
        let pose_hw = workers[0].pose_hw;
        let ocr_wh = workers[0].ocr_wh;
        Ok(Self {
            sem: Arc::new(Semaphore::new(n)),
            workers: Arc::new(Mutex::new(workers)),
            pool_size: n,
            intra_threads: intra_threads.max(1),
            pose_hw,
            ocr_wh,
        })
    }

    pub async fn recognize(&self, rgb: RgbImage, force_crop: bool) -> Result<RecognizeResponse, AlprError> {
        let _permit = self.sem.acquire().await.map_err(|_| AlprError::PoolClosed)?;
        let pool = Arc::clone(&self.workers);
        tokio::task::spawn_blocking(move || {
            let mut worker = pool
                .lock()
                .map_err(|_| AlprError::PoolClosed)?
                .pop()
                .ok_or(AlprError::PoolClosed)?;
            let res = worker.recognize_image(&rgb, force_crop);
            if let Ok(mut guard) = pool.lock() {
                guard.push(worker);
            }
            res
        })
        .await
        .map_err(|e| AlprError::Inference(e.to_string()))?
    }
}
