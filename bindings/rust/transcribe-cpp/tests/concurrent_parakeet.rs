//! Concurrent CPU streaming & batch test for Parakeet/Nemotron models.
//! Set `TRANSCRIBE_TEST_PARAKEET_MODEL=/path/to/model.gguf` to run.

use std::sync::{Arc, Barrier};
use transcribe_cpp::{
    Model, ParakeetStreamOptions, RunOptions, SessionOptions, StreamExtension, StreamOptions,
};

fn read_smaps_kb() -> (u64, u64, u64) {
    let Ok(text) = std::fs::read_to_string("/proc/self/smaps_rollup") else {
        return (0, 0, 0);
    };
    let mut rss = 0;
    let mut pss = 0;
    let mut priv_dirty = 0;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("Rss:") {
            rss = rest.split_whitespace().next().and_then(|s| s.parse().ok()).unwrap_or(0);
        } else if let Some(rest) = line.strip_prefix("Pss:") {
            pss = rest.split_whitespace().next().and_then(|s| s.parse().ok()).unwrap_or(0);
        } else if let Some(rest) = line.strip_prefix("Private_Dirty:") {
            priv_dirty = rest.split_whitespace().next().and_then(|s| s.parse().ok()).unwrap_or(0);
        }
    }
    (rss, pss, priv_dirty)
}

fn synthetic_speech_like_pcm(seconds: f32) -> Vec<f32> {
    let n = (16000.0 * seconds) as usize;
    (0..n)
        .map(|i| {
            let t = i as f32 / 16000.0;
            0.15 * (2.0 * std::f32::consts::PI * 220.0 * t).sin()
                + 0.08 * (2.0 * std::f32::consts::PI * 440.0 * t).sin()
        })
        .collect()
}

#[test]
fn parakeet_five_concurrent_sessions_share_one_model() {
    let Ok(model_path) = std::env::var("TRANSCRIBE_TEST_PARAKEET_MODEL") else {
        eprintln!("skip parakeet_five_concurrent_sessions_share_one_model: TRANSCRIBE_TEST_PARAKEET_MODEL unset");
        return;
    };

    let model = Model::load(&model_path).expect("load parakeet model");
    assert!(
        model.supports_concurrent_sessions(),
        "expected CPU parakeet model to support concurrent sessions (arch={} backend={})",
        model.arch(),
        model.backend()
    );

    let (rss0, pss0, priv0) = read_smaps_kb();
    eprintln!(
        "[mem after 1 Model load] RSS={:.1} MiB PSS={:.1} MiB Private_Dirty={:.1} MiB",
        rss0 as f64 / 1024.0,
        pss0 as f64 / 1024.0,
        priv0 as f64 / 1024.0
    );

    let n_slots = 5usize;
    let barrier = Arc::new(Barrier::new(n_slots));
    let pcm = Arc::new(synthetic_speech_like_pcm(2.5));

    let mut handles = Vec::with_capacity(n_slots);
    for slot in 0..n_slots {
        let m = model.clone();
        let b = Arc::clone(&barrier);
        let audio = Arc::clone(&pcm);
        handles.push(std::thread::spawn(move || {
            let sess_opts = SessionOptions {
                n_threads: 1,
                ..Default::default()
            };
            let mut session = m
                .concurrent_session_with(&sess_opts)
                .expect("concurrent_session_with");
            let stream_opts = StreamOptions {
                family: Some(StreamExtension::ParakeetStream(ParakeetStreamOptions {
                    att_context_right: Some(6),
                })),
                ..Default::default()
            };

            // Wait until all 5 threads are ready so all 5 stream simultaneously
            b.wait();

            let mut finals = Vec::new();
            for _turn in 0..2 {
                let mut stream = session
                    .stream(&RunOptions::default(), &stream_opts)
                    .expect("stream begin without Busy");
                for chunk in audio.chunks(4000) {
                    stream.feed(chunk).expect("stream feed");
                }
                let upd = stream.finalize().expect("stream finalize");
                assert!(upd.is_final);
                finals.push(stream.text().full);
                drop(stream);
            }

            // Also verify concurrent batch run() on the same shared model
            b.wait();
            let batch = session.run(&audio, &RunOptions::default()).expect("batch run");
            (slot, finals, batch.text)
        }));
    }

    let mut results = Vec::new();
    for h in handles {
        results.push(h.join().expect("worker thread panicked"));
    }

    let (rss1, pss1, priv1) = read_smaps_kb();
    eprintln!(
        "[mem after 5 concurrent streams + 5 batch runs] RSS={:.1} MiB PSS={:.1} MiB Private_Dirty={:.1} MiB",
        rss1 as f64 / 1024.0,
        pss1 as f64 / 1024.0,
        priv1 as f64 / 1024.0
    );

    // All 5 slots must have produced deterministic identical outputs
    let first_finals = &results[0].1;
    let first_batch = &results[0].2;
    for (slot, finals, batch) in &results {
        assert_eq!(finals, first_finals, "slot {slot} streaming output diverged");
        assert_eq!(batch, first_batch, "slot {slot} batch output diverged");
    }
}