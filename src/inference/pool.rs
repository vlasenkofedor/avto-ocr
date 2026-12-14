use std::{
    collections::HashMap,
    path::Path,
    sync::{Arc, Mutex},
    time::Instant,
};

use image::RgbImage;
use tokio::sync::{Mutex as AsyncMutex, Semaphore};

const MAX_CAMERA_LOCKS: usize = 256;

use crate::{
    domain::{
        tracker::{StreamFrameResponse, StreamRegistry},
        types::RecognizeResponse,
    },
    error::AlprError,
    inference::engine::AlprWorker,
    metrics::ServerMetrics,
};

#[derive(Clone)]
pub struct AlprPool {
    sem: Arc<Semaphore>,
    workers: Arc<Mutex<Vec<(usize, AlprWorker)>>>,
    pin_cores: Arc<Vec<core_affinity::CoreId>>,
    streams: StreamRegistry,
    camera_locks: Arc<Mutex<HashMap<String, Arc<AsyncMutex<()>>>>>,
    pub metrics: Arc<ServerMetrics>,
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
        pin_big_cores: bool,
    ) -> Result<Self, AlprError> {
        let n = pool_size.max(1);
        let env = ort::init()
            .with_name("avto_alpr")
            .build()
            .map_err(|e| AlprError::Inference(e.to_string()))?;
        let mut workers = Vec::with_capacity(n);
        for idx in 0..n {
            workers.push((
                idx,
                AlprWorker::new(&env, pose_path, ocr_path, intra_threads.max(1), det_conf)?,
            ));
        }
        let pose_hw = workers[0].1.pose_hw;
        let ocr_wh = workers[0].1.ocr_wh;
        let pin_cores = if pin_big_cores {
            let mut ids = core_affinity::get_core_ids().unwrap_or_default();
            // On ARM big.LITTLE (e.g. RK3588), higher core IDs are typically performance cores.
            ids.reverse();
            ids.truncate(n);
            ids
        } else {
            Vec::new()
        };
        Ok(Self {
            sem: Arc::new(Semaphore::new(n)),
            workers: Arc::new(Mutex::new(workers)),
            pin_cores: Arc::new(pin_cores),
            streams: StreamRegistry::default(),
            camera_locks: Arc::new(Mutex::new(HashMap::new())),
            metrics: ServerMetrics::new(),
            pool_size: n,
            intra_threads: intra_threads.max(1),
            pose_hw,
            ocr_wh,
        })
    }
}

struct WorkerLease {
    pool: Arc<Mutex<Vec<(usize, AlprWorker)>>>,
    item: Option<(usize, AlprWorker)>,
}

impl WorkerLease {
    fn acquire(pool: Arc<Mutex<Vec<(usize, AlprWorker)>>>) -> Result<Self, AlprError> {
        let item = pool
            .lock()
            .map_err(|_| AlprError::PoolClosed)?
            .pop()
            .ok_or(AlprError::PoolClosed)?;
        Ok(Self {
            pool,
            item: Some(item),
        })
    }

    fn worker_mut(&mut self) -> Result<(usize, &mut AlprWorker), AlprError> {
        let (idx, worker) = self.item.as_mut().ok_or(AlprError::PoolClosed)?;
        Ok((*idx, worker))
    }
}

impl Drop for WorkerLease {
    fn drop(&mut self) {
        if let Some(item) = self.item.take() {
            let mut guard = self
                .pool
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.push(item);
        }
    }
}

impl AlprPool {
    fn camera_lock(&self, camera_id: &str) -> Arc<AsyncMutex<()>> {
        let mut guard = self
            .camera_locks
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(lock) = guard.get(camera_id) {
            return Arc::clone(lock);
        }
        if guard.len() >= MAX_CAMERA_LOCKS {
            guard.retain(|_, v| Arc::strong_count(v) > 1);
            if guard.len() >= MAX_CAMERA_LOCKS
                && let Some(key) = guard.keys().next().cloned()
            {
                guard.remove(&key);
            }
        }
        let lock = Arc::new(AsyncMutex::new(()));
        guard.insert(camera_id.to_string(), Arc::clone(&lock));
        lock
    }

    async fn with_worker<R, F>(&self, f: F) -> Result<R, AlprError>
    where
        R: Send + 'static,
        F: FnOnce(&mut AlprWorker) -> Result<R, AlprError> + Send + 'static,
    {
        let tw = Instant::now();
        let _permit = self
            .sem
            .acquire()
            .await
            .map_err(|_| AlprError::PoolClosed)?;
        self.metrics
            .hist_pool_wait_ms
            .observe_ms(tw.elapsed().as_secs_f64() * 1000.0);
        let pool = Arc::clone(&self.workers);
        let pin_cores = Arc::clone(&self.pin_cores);
        tokio::task::spawn_blocking(move || {
            let mut lease = WorkerLease::acquire(pool)?;
            let (idx, worker) = lease.worker_mut()?;
            if !pin_cores.is_empty() {
                core_affinity::set_for_current(pin_cores[idx % pin_cores.len()]);
            }
            f(worker)
        })
        .await
        .map_err(|e| AlprError::Inference(e.to_string()))?
    }

    pub fn tracker_stats(&self) -> (usize, usize) {
        self.streams.stats()
    }

    pub async fn recognize_stream(
        &self,
        rgb: RgbImage,
        camera_id: String,
        frame_id: Option<u64>,
        motion_gate: bool,
    ) -> Result<StreamFrameResponse, AlprError> {
        let cam_lock = self.camera_lock(&camera_id);
        let _cam_guard = cam_lock.lock().await;
        let streams = self.streams.clone();
        let metrics = Arc::clone(&self.metrics);
        self.with_worker(move |worker| {
            worker.recognize_stream_frame(
                &rgb,
                &camera_id,
                frame_id,
                motion_gate,
                &streams,
                &metrics,
            )
        })
        .await
    }

    pub async fn recognize(
        &self,
        rgb: RgbImage,
        force_crop: bool,
    ) -> Result<RecognizeResponse, AlprError> {
        let metrics = Arc::clone(&self.metrics);
        self.with_worker(move |worker| worker.recognize_image(&rgb, force_crop, &metrics))
            .await
    }
}
