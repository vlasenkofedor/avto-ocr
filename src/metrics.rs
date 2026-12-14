use std::sync::{
    Arc,
    atomic::{AtomicU64, AtomicUsize, Ordering},
};

const BUCKETS_MS: [f64; 13] = [
    1.0, 2.0, 5.0, 10.0, 15.0, 20.0, 30.0, 50.0, 75.0, 100.0, 150.0, 250.0, 500.0,
];

pub struct AtomicHistogram {
    buckets: [AtomicU64; 14], // 13 finite bounds + +Inf
    sum_us: AtomicU64,
    count: AtomicU64,
}

impl Default for AtomicHistogram {
    fn default() -> Self {
        Self {
            buckets: std::array::from_fn(|_| AtomicU64::new(0)),
            sum_us: AtomicU64::new(0),
            count: AtomicU64::new(0),
        }
    }
}

impl AtomicHistogram {
    pub fn observe_ms(&self, ms: f64) {
        let v = ms.max(0.0);
        for (i, &bound) in BUCKETS_MS.iter().enumerate() {
            if v <= bound {
                self.buckets[i].fetch_add(1, Ordering::Relaxed);
            }
        }
        self.buckets[BUCKETS_MS.len()].fetch_add(1, Ordering::Relaxed);
        self.sum_us
            .fetch_add((v * 1000.0) as u64, Ordering::Relaxed);
        self.count.fetch_add(1, Ordering::Relaxed);
    }

    pub fn render(&self, name: &str, help: &str) -> String {
        let mut out = format!("# HELP {name} {help}\n# TYPE {name} histogram\n");
        for (i, &bound) in BUCKETS_MS.iter().enumerate() {
            let c = self.buckets[i].load(Ordering::Relaxed);
            out.push_str(&format!("{name}_bucket{{le=\"{bound:.0}\"}} {c}\n"));
        }
        let inf = self.buckets[BUCKETS_MS.len()].load(Ordering::Relaxed);
        let sum_ms = self.sum_us.load(Ordering::Relaxed) as f64 / 1000.0;
        let cnt = self.count.load(Ordering::Relaxed);
        out.push_str(&format!("{name}_bucket{{le=\"+Inf\"}} {inf}\n"));
        out.push_str(&format!("{name}_sum {sum_ms:.3}\n"));
        out.push_str(&format!("{name}_count {cnt}\n"));
        out
    }
}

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
    pub motion_skipped: AtomicU64,
    pub out_of_order_dropped: AtomicU64,
    pub locked_revalidations: AtomicU64,
    pub hist_request_ms: AtomicHistogram,
    pub hist_pool_wait_ms: AtomicHistogram,
    pub hist_detect_ms: AtomicHistogram,
    pub hist_ocr_ms: AtomicHistogram,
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
        self.hist_detect_ms.observe_ms(f64::from(det_ms));
        self.hist_ocr_ms.observe_ms(f64::from(ocr_ms));
        self.hist_request_ms.observe_ms(f64::from(total_ms));
    }

    pub fn render_prometheus(
        &self,
        active_cameras: usize,
        active_tracks: usize,
        pool_size: usize,
    ) -> String {
        let mut s = format!(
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
                "alpr_motion_skipped_total {}\n",
                "alpr_out_of_order_frames_dropped_total {}\n",
                "alpr_locked_revalidations_total {}\n",
                "# TYPE alpr_tracker_active_cameras gauge\n",
                "alpr_tracker_active_cameras {}\n",
                "# TYPE alpr_tracker_active_tracks gauge\n",
                "alpr_tracker_active_tracks {}\n",
                "# TYPE alpr_worker_pool_size gauge\n",
                "alpr_worker_pool_size {}\n",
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
            self.motion_skipped.load(Ordering::Relaxed),
            self.out_of_order_dropped.load(Ordering::Relaxed),
            self.locked_revalidations.load(Ordering::Relaxed),
            active_cameras,
            active_tracks,
            pool_size,
        );
        s.push_str(&self.hist_request_ms.render(
            "alpr_request_duration_ms",
            "Total server inference latency in ms",
        ));
        s.push_str(&self.hist_pool_wait_ms.render(
            "alpr_pool_wait_ms",
            "Worker pool semaphore queue wait in ms",
        ));
        s.push_str(
            &self
                .hist_detect_ms
                .render("alpr_stage_detect_ms", "YOLO detector stage latency in ms"),
        );
        s.push_str(
            &self
                .hist_ocr_ms
                .render("alpr_stage_ocr_ms", "OCR + warp stage latency in ms"),
        );
        s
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
