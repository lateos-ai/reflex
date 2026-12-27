//! The opt-in `timings` object on `/v1/classify` and `/v1/systemone` responses
//! (`"timings": true` in the request). It lets a caller split the time it measured
//! into the platform's share (everything outside this process: a serverless
//! scheduler starting a container, the network), this sidecar's share, and the
//! engine's. Without the flag a response is byte-identical to before.
//!
//! A caller's measured wait minus `adapter_ms` is time spent outside this
//! process. `adapter_ms` minus `engine.model_ms` is time spent in this process
//! but not in the engine's model call: on the cold request (`first_request`) that
//! is mostly waiting for the model to load, which `engine_ready_ms` reports.

use serde::Serialize;
use serde_json::Value;

#[derive(Debug, Serialize, PartialEq)]
pub struct HttpTimings {
    /// Milliseconds from this sidecar spawning `reflex stdio` to the engine's
    /// `REFLEX_STDIO_READY` line: the engine's cold start (process start plus
    /// model load). The same on every request a process serves. `null` only if
    /// the model hadn't finished loading when the response was built.
    pub engine_ready_ms: Option<f64>,
    /// `true` on the first engine job this process accepted: the request that
    /// waited for the model to load.
    pub first_request: bool,
    /// Milliseconds from this handler receiving the parsed request to building
    /// the response, including any wait in the engine queue or for the model.
    pub adapter_ms: f64,
    /// The engine's own per-request timings (`IpcTimings` in the core crate:
    /// `parse_ms`, `model_ms`, ...), exactly as it reported them. `null` if the
    /// engine sent none.
    pub engine: Option<Value>,
}

impl HttpTimings {
    /// From the engine's `final` line `v`, the job's sequence number and the
    /// handler's elapsed time.
    pub fn new(v: &Value, seq: u64, engine_ready_ms: Option<f64>, adapter_ms: f64) -> Self {
        HttpTimings {
            engine_ready_ms,
            first_request: seq == 0,
            adapter_ms,
            engine: v.get("timings").filter(|t| t.is_object()).cloned(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn copies_the_engine_timings_and_flags_the_first_job() {
        let v = serde_json::json!({"event": "final", "ok": true,
            "timings": {"parse_ms": 0.1, "model_ms": 9.5, "pinned_seq_len": 0, "pinned_bytes": 0}});
        let t = HttpTimings::new(&v, 0, Some(1234.5), 12.0);
        assert!(t.first_request);
        assert_eq!(t.engine.as_ref().unwrap()["model_ms"], 9.5);
        let json = serde_json::to_value(&t).unwrap();
        assert_eq!(json["engine_ready_ms"], 1234.5);
        assert_eq!(json["adapter_ms"], 12.0);
        assert!(!HttpTimings::new(&v, 1, None, 1.0).first_request);
    }

    #[test]
    fn engine_is_null_when_the_engine_sent_no_timings() {
        let v = serde_json::json!({"event": "final", "ok": true});
        let json = serde_json::to_value(HttpTimings::new(&v, 3, None, 1.0)).unwrap();
        assert!(json["engine"].is_null());
        assert!(json["engine_ready_ms"].is_null());
    }
}
