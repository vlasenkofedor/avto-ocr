use std::sync::{
    Arc,
    atomic::{AtomicU64, AtomicUsize, Ordering},
};

#[derive(Default)]
pub struct ServerMetrics {
    pub requests_total: AtomicU64,
    pub requests_ok: AtomicU64,
    pub requests_4xx: AtomicU64,
    pub requests_5xx: AtomicU64,
    pub in_flight: AtomicUsize,
    pub plates_accepted: AtomicU64,
    pub rejected_geometry: AtomicU64,
    pub rejected_anti_fp: AtomicU64,
    pub ocr_skipped: AtomicU64,
    det_us_sum: AtomicU64,
    ocr_us_sum: AtomicU64,
    total_us_sum: AtomicU64,
    timing_samples: AtomicU64,
}

impl ServerMetrics {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_inference(
        &self,
        det_ms: f32,
        ocr_ms: f32,
        total_ms: f32,
        accepted: usize,
        rej_geom: usize,
        rej_fp: usize,
        ocr_skipped: usize,
    ) {
        self.plates_accepted
            .fetch_add(accepted as u64, Ordering::Relaxed);
        self.rejected_geometry
            .fetch_add(rej_geom as u64, Ordering::Relaxed);
        self.rejected_anti_fp
            .fetch_add(rej_fp as u64, Ordering::Relaxed);
        self.ocr_skipped
            .fetch_add(ocr_skipped as u64, Ordering::Relaxed);
        self.det_us_sum
            .fetch_add((det_ms.max(0.0) * 1000.0) as u64, Ordering::Relaxed);
        self.ocr_us_sum
            .fetch_add((ocr_ms.max(0.0) * 1000.0) as u64, Ordering::Relaxed);
        self.total_us_sum
            .fetch_add((total_ms.max(0.0) * 1000.0) as u64, Ordering::Relaxed);
        self.timing_samples.fetch_add(1, Ordering::Relaxed);
    }

    pub fn render_prometheus(
        &self,
        active_cameras: usize,
        active_tracks: usize,
        pool_size: usize,
    ) -> String {
        let n = self.timing_samples.load(Ordering::Relaxed).max(1) as f64;
        let det_avg = self.det_us_sum.load(Ordering::Relaxed) as f64 / (n * 1000.0);
        let ocr_avg = self.ocr_us_sum.load(Ordering::Relaxed) as f64 / (n * 1000.0);
        let tot_avg = self.total_us_sum.load(Ordering::Relaxed) as f64 / (n * 1000.0);
        format!(
            concat!(
                "# TYPE alpr_requests_total counter\n",
                "alpr_requests_total {}\n",
                "alpr_requests_ok_total {}\n",
                "alpr_requests_4xx_total {}\n",
                "alpr_requests_5xx_total {}\n",
                "# TYPE alpr_requests_in_flight gauge\n",
                "alpr_requests_in_flight {}\n",
                "# TYPE alpr_plates_accepted_total counter\n",
                "alpr_plates_accepted_total {}\n",
                "alpr_rejected_geometry_total {}\n",
                "alpr_rejected_anti_fp_total {}\n",
                "alpr_ocr_skipped_total {}\n",
                "# TYPE alpr_tracker_active_cameras gauge\n",
                "alpr_tracker_active_cameras {}\n",
                "# TYPE alpr_tracker_active_tracks gauge\n",
                "alpr_tracker_active_tracks {}\n",
                "# TYPE alpr_worker_pool_size gauge\n",
                "alpr_worker_pool_size {}\n",
                "# TYPE alpr_stage_latency_ms_avg gauge\n",
                "alpr_stage_latency_ms_avg{{stage=\"detect\"}} {:.3}\n",
                "alpr_stage_latency_ms_avg{{stage=\"ocr\"}} {:.3}\n",
                "alpr_stage_latency_ms_avg{{stage=\"total\"}} {:.3}\n",
            ),
            self.requests_total.load(Ordering::Relaxed),
            self.requests_ok.load(Ordering::Relaxed),
            self.requests_4xx.load(Ordering::Relaxed),
            self.requests_5xx.load(Ordering::Relaxed),
            self.in_flight.load(Ordering::Relaxed),
            self.plates_accepted.load(Ordering::Relaxed),
            self.rejected_geometry.load(Ordering::Relaxed),
            self.rejected_anti_fp.load(Ordering::Relaxed),
            self.ocr_skipped.load(Ordering::Relaxed),
            active_cameras,
            active_tracks,
            pool_size,
            det_avg,
            ocr_avg,
            tot_avg,
        )
    }
}

pub struct InFlightGuard {
    metrics: Arc<ServerMetrics>,
}

impl InFlightGuard {
    pub fn enter(metrics: Arc<ServerMetrics>) -> Self {
        metrics.requests_total.fetch_add(1, Ordering::Relaxed);
        metrics.in_flight.fetch_add(1, Ordering::Relaxed);
        Self { metrics }
    }
}

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        self.metrics.in_flight.fetch_sub(1, Ordering::Relaxed);
    }
}
