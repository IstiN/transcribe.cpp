//! Native Zapformer streaming & concurrent CPU session test for GigaAM-v4.
//! Set `TRANSCRIBE_TEST_GIGAAM_MODEL=/path/to/gigaam-v4-e2e-rnnt-*.gguf` to run.
//! Optionally set `TRANSCRIBE_TEST_GIGAAM_SAMPLES_DIR=/workspace/asr-bench/samples`.

use std::path::Path;
use std::sync::{Arc, Barrier};
use std::time::Instant;
use transcribe_cpp::{Model, RunOptions, SessionOptions, StreamOptions};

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

fn load_wav_16k(path: &Path) -> Vec<f32> {
    let mut reader = hound::WavReader::open(path).expect("open wav");
    let spec = reader.spec();
    assert_eq!(spec.sample_rate, 16000, "expected 16kHz wav: {:?}", path);
    match spec.sample_format {
        hound::SampleFormat::Int => reader
            .samples::<i16>()
            .map(|s| s.expect("sample") as f32 / 32768.0)
            .collect(),
        hound::SampleFormat::Float => reader.samples::<f32>().map(|s| s.expect("sample")).collect(),
    }
}

fn synthetic_pcm(seconds: f32) -> Vec<f32> {
    let n = (16000.0 * seconds) as usize;
    (0..n)
        .map(|i| {
            let t = i as f32 / 16000.0;
            0.12 * (2.0 * std::f32::consts::PI * 220.0 * t).sin()
        })
        .collect()
}

fn run_stream_bench(model: &Model, pcm: &[f32], n_threads: i32, feed_ms: usize) -> (String, Vec<f64>, Option<usize>, f64) {
    let mut sess = model
        .concurrent_session_with(&SessionOptions {
            n_threads,
            ..Default::default()
        })
        .expect("concurrent_session_with");
    let run_opts = RunOptions::default();
    let stream_opts = StreamOptions::default();
    let mut stream = sess.stream(&run_opts, &stream_opts).expect("stream begin");

    let step = 16 * feed_ms; // 16 samples/ms
    let mut chunk_ms = Vec::new();
    let mut first_partial_audio_ms = None;
    let mut fed_samples = 0usize;

    for chunk in pcm.chunks(step) {
        let t0 = Instant::now();
        let upd = stream.feed(chunk).expect("stream feed");
        let elapsed = t0.elapsed().as_secs_f64() * 1000.0;
        fed_samples += chunk.len();
        chunk_ms.push(elapsed);
        if first_partial_audio_ms.is_none() && (upd.committed_changed || upd.tentative_changed) {
            let txt = stream.text().display();
            if !txt.trim().is_empty() {
                first_partial_audio_ms = Some(fed_samples / 16);
            }
        }
    }

    let t_fin = Instant::now();
    stream.finalize().expect("stream finalize");
    let final_ms = t_fin.elapsed().as_secs_f64() * 1000.0;
    let text = stream.text().full.trim().to_string();
    (text, chunk_ms, first_partial_audio_ms, final_ms)
}

#[test]
fn gigaam_v4_streaming_and_concurrent_sessions() {
    let Ok(model_path) = std::env::var("TRANSCRIBE_TEST_GIGAAM_MODEL") else {
        eprintln!("skip gigaam_v4_streaming_and_concurrent_sessions: TRANSCRIBE_TEST_GIGAAM_MODEL unset");
        return;
    };

    let model = Model::load(&model_path).expect("load gigaam-v4 model");
    assert!(model.capabilities().unwrap().supports_streaming, "GigaAM-v4 must advertise supports_streaming");
    assert!(model.supports_concurrent_sessions(), "CPU GigaAM-v4 must support concurrent sessions");

    let (rss0, pss0, priv0) = read_smaps_kb();
    eprintln!(
        "[MEM 0: after Model::load] RSS={:.1} MiB PSS={:.1} MiB Private_Dirty={:.1} MiB",
        rss0 as f64 / 1024.0, pss0 as f64 / 1024.0, priv0 as f64 / 1024.0
    );

    if let Ok(dir) = std::env::var("TRANSCRIBE_TEST_GIGAAM_SAMPLES_DIR") {
        let samples = [
            "tts_ru_medium.wav",
            "tts_en_medium.wav",
            "tts_mix_ruen.wav",
            "tts_mix_ruen2.wav",
            "fleurs_ru_11s.wav",
            "jfk_en_11s.wav",
        ];
        let mut offline_sess = model
            .concurrent_session_with(&SessionOptions { n_threads: 4, ..Default::default() })
            .expect("offline session");

        for name in samples {
            let p = Path::new(&dir).join(name);
            if !p.exists() {
                continue;
            }
            let pcm = load_wav_16k(&p);
            let dur_s = pcm.len() as f64 / 16000.0;

            let t0 = Instant::now();
            let off_res = offline_sess.run(&pcm, &RunOptions::default()).expect("offline transcribe");
            let off_ms = t0.elapsed().as_secs_f64() * 1000.0;

            let (st1, ms1, fp1, fin1) = run_stream_bench(&model, &pcm, 1, 320);
            let (st4, ms4, _fp4, fin4) = run_stream_bench(&model, &pcm, 4, 320);

            let avg1 = ms1.iter().sum::<f64>() / ms1.len().max(1) as f64;
            let avg4 = ms4.iter().sum::<f64>() / ms4.len().max(1) as f64;
            assert_eq!(st1, st4, "1T and 4T streaming must produce identical text for {name}");
            assert!(!st1.is_empty(), "streaming produced empty text for {name}");

            eprintln!(
                "SAMPLE={name} ({dur_s:.2}s) | off={off_ms:.0}ms | 1T chunk_avg={avg1:.1}ms fin={fin1:.1}ms first_partial={fp1:?}ms | 4T chunk_avg={avg4:.1}ms fin={fin4:.1}ms"
            );
            eprintln!("  OFFLINE: {}", off_res.text);
            eprintln!("  STREAM : {}", st1);
        }
    }

    // Concurrent streaming test: 10 parallel sessions on ONE shared Model
    let conc_pcm: Arc<Vec<f32>> = Arc::new(
        std::env::var("TRANSCRIBE_TEST_GIGAAM_SAMPLES_DIR")
            .ok()
            .map(|d| Path::new(&d).join("tts_mix_ruen.wav"))
            .filter(|p| p.exists())
            .map(|p| load_wav_16k(&p))
            .unwrap_or_else(|| synthetic_pcm(2.5)),
    );

    let (ref_text, _, _, _) = run_stream_bench(&model, &conc_pcm, 1, 320);

    for n_slots in [5usize, 10usize] {
        let barrier = Arc::new(Barrier::new(n_slots));
        let mut handles = Vec::with_capacity(n_slots);
        let t_all = Instant::now();
        for _ in 0..n_slots {
            let m = model.clone();
            let b = Arc::clone(&barrier);
            let pcm = Arc::clone(&conc_pcm);
            handles.push(std::thread::spawn(move || {
                let mut sess = m
                    .concurrent_session_with(&SessionOptions { n_threads: 1, ..Default::default() })
                    .expect("concurrent_session_with");
                let mut stream = sess
                    .stream(&RunOptions::default(), &StreamOptions::default())
                    .expect("stream begin");
                b.wait();
                for chunk in pcm.chunks(5120) {
                    stream.feed(chunk).expect("feed");
                }
                stream.finalize().expect("finalize");
                let out = stream.text().full.trim().to_string();
                drop(stream);
                (out, sess)
            }));
        }
        let mut kept_sessions = Vec::with_capacity(n_slots);
        for h in handles {
            let (out, sess) = h.join().expect("thread join");
            assert_eq!(out, ref_text, "concurrent streaming output diverged from reference!");
            kept_sessions.push(sess);
        }
        let wall_ms = t_all.elapsed().as_secs_f64() * 1000.0;
        let (rss, pss, priv_d) = read_smaps_kb();
        eprintln!(
            "[MEM {n_slots} concurrent sessions alive] wall={wall_ms:.0}ms RSS={:.1} MiB PSS={:.1} MiB Private_Dirty={:.1} MiB (+{:.1} MiB/session)",
            rss as f64 / 1024.0,
            pss as f64 / 1024.0,
            priv_d as f64 / 1024.0,
            (priv_d.saturating_sub(priv0)) as f64 / 1024.0 / n_slots as f64,
        );
        drop(kept_sessions);
    }
}
