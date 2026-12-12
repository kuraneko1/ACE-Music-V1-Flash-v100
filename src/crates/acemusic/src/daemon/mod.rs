//! The service core: admission, the queue and task control.
//! Model parameter validation and Session's computation operations stay in Python.
mod api;
mod engine;
mod launch;
mod library;
mod profile;
mod proxy;
mod store;
mod web_files;
#[cfg(windows)]
mod windows_job;

use anyhow::{Context, Result, bail};
use clap::ArgMatches;
use engine::Engine;
use fs2::FileExt;
use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};
use store::{Job, Store, now};
use uuid::Uuid;

pub fn new_id() -> String {
    Uuid::new_v4().simple().to_string()
}

pub struct App {
    root: PathBuf,
    store: Mutex<Store>,
    profiles: Mutex<profile::Profiles>,
    profile_thread: Mutex<Option<std::thread::JoinHandle<()>>>,
    engine: OnceLock<Engine>,
    info: Mutex<Value>,
    settings: Mutex<Value>,
    /// Launch arguments for explicit service-start compatibility checks.
    launch_options: Value,
    /// The computer, the recommended plan and what this launch applied of it.
    launch: Value,
    startup_models: Mutex<Vec<Value>>,
    startup_warmup: Mutex<Value>,
    hardware: Mutex<Value>,
    /// Serializes user mutations and dispatch.
    /// Never hold the store lock across an engine call: its reader must persist replies' facts.
    admission: Mutex<()>,
    /// An assigned group owns the workers until idle, even if one member has already paused.
    assigned: AtomicBool,
    assigned_jobs: Mutex<Vec<String>>,
    closing: AtomicBool,
    restart: AtomicBool,
}

impl App {
    fn engine(&self) -> &Engine {
        self.engine
            .get()
            .expect("engine initialized before HTTP admission")
    }

    fn fact(&self, fact: Value) {
        match fact["kind"].as_str().unwrap_or("") {
            "hardware" => *self.hardware.lock().unwrap() = fact["data"].clone(),
            "model_warmup" => {
                let data = &fact["data"];
                if let Some(component @ ("lm" | "dit" | "decoder")) = data["component"].as_str() {
                    self.startup_warmup.lock().unwrap()[component] = data.clone();
                    eprintln!(
                        "Warmup {component}: {} ({:.2} s)",
                        data["status"].as_str().unwrap_or("unknown"),
                        data["seconds"].as_f64().unwrap_or(0.0)
                    );
                }
            }
            "model_load" => {
                let model = fact["data"].clone();
                if let Some(line) = crate::service::startup::model_line(&model) {
                    eprintln!("{line}");
                    let mut models = self.startup_models.lock().unwrap();
                    if let Some(previous) = models.iter_mut().find(|previous| {
                        previous["name"] == model["name"]
                            && previous["path"] == model["path"]
                            && previous["backend"] == model["backend"]
                    }) {
                        *previous = model;
                    } else {
                        if models.len() >= 64 {
                            models.remove(0);
                        }
                        models.push(model);
                    }
                }
            }
            "profile" => {
                if let Err(error) = self.profiles.lock().unwrap().fact(&fact) {
                    eprintln!("Saving benchmark measurements: {error:#}");
                }
            }
            "capabilities" => *self.info.lock().unwrap() = fact["data"].clone(),
            "warmup_metrics" => {
                if let Err(error) = self
                    .store
                    .lock()
                    .unwrap()
                    .put_document("warmup-metrics", &fact["data"])
                {
                    eprintln!("Saving warmup metrics: {error:#}");
                }
            }
            "idle" => {
                let ids = self.assigned_jobs.lock().unwrap().clone();
                if let Err(error) = self.store.lock().unwrap().finish_group(&ids) {
                    eprintln!("Finishing model group: {error:#}");
                    self.info.lock().unwrap()["readiness"] = json!("failed");
                }
                self.assigned_jobs.lock().unwrap().clear();
                self.assigned.store(false, Ordering::Release);
            }
            "disconnected" => {
                let mut info = self.info.lock().unwrap();
                info["readiness"] = json!("failed");
                info["error"] = fact["error"].clone();
                drop(info);
                self.assigned_jobs.lock().unwrap().clear();
                self.assigned.store(false, Ordering::Release);
                if let Err(error) = self.store.lock().unwrap().recover() {
                    eprintln!("Recovery: {error:#}");
                }
            }
            _ => {
                if let Err(error) = self.store.lock().unwrap().fact(&fact) {
                    eprintln!("Rejected engine fact: {error:#}");
                    self.info.lock().unwrap()["readiness"] = json!("failed");
                }
            }
        }
    }

    /// A Retake reserves the next execution before its source has finished draining.
    /// Keep the public `current` value during that handoff.
    fn current_group(&self) -> Result<Vec<String>> {
        let jobs = self.store.lock().unwrap().jobs()?;
        if let Some(job) = jobs
            .iter()
            .rev()
            .find(|job| job.reserved && job.enqueued && job.status == "queued")
        {
            return Ok(vec![job.id.clone()]);
        }
        Ok(self.assigned_jobs.lock().unwrap().clone())
    }

    fn info(&self) -> Result<Value> {
        let mut info = self.info.lock().unwrap().clone();
        // Worker metadata changes during warmup and model reload. Read that metadata
        // from Python while keeping Rust's admission/readiness decision authoritative.
        if info["readiness"] == "warming"
            && let Ok(reply) = self.engine().call("hello", json!({}))
            && let Some(fields) = reply["info"].as_object()
        {
            for (key, value) in fields {
                if key != "readiness" {
                    info[key] = value.clone();
                }
            }
        }
        let jobs = self.store.lock().unwrap().jobs()?;
        // Python reports the assigned group until every member and its reader have drained.
        let running = self.current_group()?;
        let queued: Vec<_> = jobs
            .iter()
            .filter(|job| job.enqueued && job.status == "queued" && !job.reserved)
            .map(|job| job.id.clone())
            .collect();
        info["busy"] = json!(!running.is_empty());
        info["current"] = json!(running.first());
        info["running"] = json!(running);
        info["queued"] = json!(queued);
        if self.profiles.lock().unwrap().active() {
            info["readiness"] = json!("profiling");
        }
        // Model capacity belongs to the internal executor contract, not the public HTTP schema.
        if let Some(fields) = info.as_object_mut() {
            fields.remove("max_batch");
            fields.remove("error");
        }
        Ok(info)
    }

    fn require_ready(&self) -> Result<()> {
        if self.closing.load(Ordering::Acquire) {
            bail!("Service is shutting down");
        }
        if self.profiles.lock().unwrap().active() {
            bail!("A performance profile is running");
        }
        match self.info.lock().unwrap()["readiness"].as_str() {
            Some("cold") => bail!("Load the resident models before generating"),
            Some("warming") => bail!("The models are warming up"),
            Some("failed") => bail!("Model warmup failed; check the service log and restart"),
            _ => {}
        }
        Ok(())
    }

    fn create(&self, input: Value) -> Result<Value> {
        let _admission = self.admission.lock().unwrap();
        self.require_ready()?;
        let first = self.engine().call("normalize", input.clone())?;
        let count = first["batch_count"]
            .as_u64()
            .filter(|count| *count > 0)
            .context("Batch must be a positive integer")?;
        let first_seed = first["options"]["seed"].clone();
        let mut jobs = Vec::new();
        for index in 0..count {
            let normalized = if index == 0 {
                first.clone()
            } else {
                self.engine().call(
                    "normalize_next",
                    json!({
                        "input": input, "first_seed": first_seed, "index": index,
                    }),
                )?
            };
            let options = normalized["options"].clone();
            let id = new_id();
            fs::create_dir_all(self.root.join(&id))?;
            jobs.push(Job {
                id,
                status: "queued".into(),
                saved_status: "queued".into(),
                enqueued: true,
                loaded: true,
                song: library::song(&options, &input),
                options,
                input: input.clone(),
                parameter_contract: json!({
                    "schema": normalized["schema"],
                    "model_revision": normalized["model_revision"],
                }),
                attempt: String::new(),
                checkpoint: None,
                samples: 0,
                saved_samples: 0,
                group_key: normalized["group_key"]
                    .as_str()
                    .context("Missing engine group key")?
                    .into(),
                capacity: normalized["capacity"].as_u64().unwrap_or(1).clamp(1, 4) as usize,
                updated: now(),
                elapsed: 0.0,
                intent: None,
                engine_seq: 0,
                reserved: false,
            });
        }
        let mut store = self.store.lock().unwrap();
        for job in &jobs {
            store.save(job, Vec::new())?;
        }
        drop(store);
        // The workers are reserved before create returns, so an immediate info
        // or model-initialize request must already see the new assignment.
        self.dispatch_admitted()?;
        let first = self.store.lock().unwrap().get(&jobs[0].id)?;
        let mut response =
            first.public_with_cover(self.root.join(&first.id).join("cover-3.png").is_file());
        response["batch"] = json!(jobs.iter().map(|j| &j.id).collect::<Vec<_>>());
        Ok(response)
    }

    /// Dispatch order and the rules for which songs can decode together.
    /// Persist the assignment before sending it so a crash cannot silently replay it.
    fn dispatch(&self) -> Result<()> {
        let _admission = self.admission.lock().unwrap();
        self.dispatch_admitted()
    }

    /// The caller holds admission, whether dispatching from create or the scheduler.
    fn dispatch_admitted(&self) -> Result<()> {
        if self.assigned.load(Ordering::Acquire) || self.require_ready().is_err() {
            return Ok(());
        }
        let mut store = self.store.lock().unwrap();
        let mut jobs = store.jobs()?;
        // Stable sorting preserves the order of chained handoffs and of ordinary queued jobs.
        jobs.sort_by_key(|job| !job.reserved);
        let Some(first) = jobs
            .iter()
            .find(|job| job.enqueued && job.status == "queued")
        else {
            return Ok(());
        };
        let capacity = if first.checkpoint.is_some() || first.reserved {
            1
        } else {
            first.capacity
        };
        let mut group = Vec::new();
        for job in jobs
            .iter()
            .filter(|job| job.enqueued && job.status == "queued")
        {
            if group.len() >= capacity {
                break;
            }
            if !group.is_empty() && (job.group_key != first.group_key || job.checkpoint.is_some()) {
                // Scan past incompatible songs to fill the current group.
                continue;
            }
            let mut job = job.clone();
            job.attempt = new_id();
            job.engine_seq = 0;
            if !job.reserved {
                job.intent = None;
            }
            job.reserved = false;
            job.enqueued = false;
            store.transition(&mut job, "dispatching")?;
            group.push(job);
        }
        drop(store);
        *self.assigned_jobs.lock().unwrap() = group.iter().map(|job| job.id.clone()).collect();
        self.assigned.store(true, Ordering::Release);
        let specs: Vec<_> = group
            .iter()
            .map(|job| {
                json!({
                    "id": job.id,
                    "attempt": job.attempt,
                    "options": job.options,
                    "checkpoint": job.checkpoint,
                    "elapsed": job.elapsed,
                    "cancel": job.intent.is_some(),
                })
            })
            .collect();
        if let Err(error) = self.engine().call("start", json!({"jobs":specs})) {
            // A timed-out assignment is uncertain: fail closed and require a service restart.
            self.info.lock().unwrap()["readiness"] = json!("failed");
            let mut store = self.store.lock().unwrap();
            for mut job in group {
                store.transition(&mut job, "failed")?;
                store.save(
                    &job,
                    vec![json!({"event":"error","message":error.to_string()})],
                )?;
            }
        }
        Ok(())
    }

    /// Control preconditions, and the order of snapshot and cancellation.
    fn control(&self, id: &str, action: &str, data: Value) -> Result<Value> {
        let _admission = self.admission.lock().unwrap();
        let mut job = self.get_session(id)?;
        match action {
            "pause" | "stop" => self.cancel(&mut job, action)?,
            "resume" => {
                self.require_ready()?;
                if job.status != "paused" {
                    bail!("Only a paused version can resume");
                }
                self.check_model_settings(&job)?;
                if !self.current_group()?.is_empty() {
                    bail!("Pause or stop the current generation first");
                }
                job.reserved = true;
                job.enqueued = true;
                // Resuming removes the previous cancel marker.
                // Only a new control arriving after this reservation may cancel it again.
                job.intent = None;
                self.store.lock().unwrap().transition(&mut job, "queued")?;
            }
            "retake" => {
                self.require_ready()?;
                self.check_model_settings(&job)?;
                let running = self.current_group()?;
                if !running.is_empty() && running != [id] {
                    bail!("Pause the running version first");
                }
                let mut branch = job.clone();
                let source_song = job.public_with_cover(
                    self.root.join(&job.id).join("cover-3.png").is_file(),
                )["song"].clone();
                // A new version keeps only title/workspace. Ratings and uploaded covers
                // belong to the source song and must not leak into its new version.
                branch.song = json!({
                    "title": source_song["title"],
                    "workspace": source_song["workspace"],
                    "rating": 0,
                });
                branch.id = new_id();
                branch.attempt = new_id();
                branch.status = "preparing".into();
                branch.engine_seq = 0;
                branch.samples = 0;
                branch.saved_samples = 0;
                branch.checkpoint = None;
                branch.intent = None;
                branch.updated = now();
                branch.elapsed = 0.0;
                branch.reserved = true;
                branch.enqueued = true;
                branch.loaded = true;
                fs::create_dir_all(self.root.join(&branch.id))?;
                self.store.lock().unwrap().save(&branch, vec![])?;
                let mut request = data;
                request["id"] = json!(branch.id);
                request["attempt"] = json!(branch.attempt);
                request["source"] = json!({
                    "id": job.id,
                    "attempt": job.attempt,
                    "options": job.options,
                    "checkpoint": job.checkpoint,
                });
                match self.engine().call("retake", request) {
                    Ok(result) => {
                        branch = self.store.lock().unwrap().get(&branch.id)?;
                        branch.options = result["options"].clone();
                        branch.checkpoint = result["checkpoint"].as_str().map(String::from);
                        branch.samples = result["samples"].as_u64().unwrap_or(0);
                        if running == [id] {
                            // The source is cancelled after the snapshot is taken, without
                            // the public pausing event emitted by an explicit pause request.
                            if job.reserved && job.enqueued && job.status == "queued" {
                                // A chained Retake can cancel a reserved branch before its
                                // predecessor has drained. Deliver that cancel when it starts.
                                job.intent = Some("pause".into());
                                self.store.lock().unwrap().save(&job, vec![])?;
                            } else {
                                self.engine()
                                    .call("cancel", json!({"id":job.id,"attempt":job.attempt}))?;
                            }
                        }
                        self.store
                            .lock()
                            .unwrap()
                            .transition(&mut branch, "queued")?;
                        job = branch;
                    }
                    Err(error) => {
                        self.store.lock().unwrap().remove(&branch.id)?;
                        fs::remove_dir_all(self.root.join(&branch.id))?;
                        return Err(error);
                    }
                }
            }
            _ => bail!("Unknown control"),
        }
        let mut result =
            job.public_with_cover(self.root.join(&job.id).join("cover-3.png").is_file());
        result["batch"] = json!([job.id]);
        Ok(result)
    }

    fn check_model_settings(&self, job: &Job) -> Result<()> {
        // Sessions created before selectable depth ran with two passes.
        let previous = job.options["loop_depth"].as_u64().unwrap_or(2);
        if self.launch["loop_depth"] != previous {
            bail!("Set the core loop depth to {previous} before resuming this version");
        }
        let precision = &job.options["flash_precision"];
        if !precision.is_null() && precision != &self.info.lock().unwrap()["flash_precision"] {
            // The bare name ("BF16"), not its JSON form ("\"BF16\""): the page translates
            // this message by its exact text.
            let precision = precision
                .as_str()
                .map_or_else(|| precision.to_string(), str::to_owned);
            bail!("Initialize the model at {precision} before resuming this version");
        }
        Ok(())
    }

    fn cancel(&self, job: &mut Job, action: &str) -> Result<()> {
        let mut store = self.store.lock().unwrap();
        *job = store.get(&job.id)?;
        match job.status.as_str() {
            "queued" => {
                // The notification does not remove a waiting song from the queue.
                // Changing queued cancellation is a separate business change for review.
                if job.reserved {
                    job.intent = Some(action.into());
                }
                store.save(job, vec![json!({"event":"status", "status":"pausing"})])?;
            }
            "paused" if action == "stop" => store.transition(job, "stopped")?,
            "dispatching" | "running" | "pausing" => {
                job.intent = Some(action.into());
                store.transition(job, "pausing")?;
                drop(store);
                self.engine()
                    .call("cancel", json!({"id":job.id,"attempt":job.attempt}))?;
            }
            _ => {}
        }
        Ok(())
    }

    fn get_session(&self, id: &str) -> Result<Job> {
        let job = self.store.lock().unwrap().get(id)?;
        if job.loaded {
            return Ok(job);
        }
        let result = self.engine().call(
            "validate",
            json!({
                "id": job.id, "attempt": job.attempt, "options": job.options,
                "checkpoint": job.checkpoint, "samples": job.saved_samples,
            }),
        )?;
        if result["missing"] == true {
            bail!("No song {id}");
        }
        self.store.lock().unwrap().mark_loaded(id)
    }

    fn import(&self) -> Result<()> {
        let mut cursor = String::new();
        loop {
            let page = self.engine().call("import", json!({"after": cursor}))?;
            let mut store = self.store.lock().unwrap();
            for header in page["records"].as_array().context("Invalid legacy index")? {
                let Some(id) = header["id"].as_str().filter(|id| valid_id(id)) else {
                    continue;
                };
                if store.get(id).is_ok() {
                    continue;
                }
                let options = header["options"].clone();
                let mut song = json!({});
                let directory = self.root.join(id);
                if let Ok(record) = read_json(&directory.join("song.json")) {
                    for (key, value) in record.as_object().context("Invalid old song")? {
                        song[key] = value.clone();
                    }
                }
                let saved = header["status"].as_str().unwrap_or("failed");
                let status = saved;
                let mut job = Job {
                    id: id.into(),
                    status: status.into(),
                    saved_status: saved.into(),
                    enqueued: false,
                    loaded: false,
                    options: options.clone(),
                    input: options,
                    parameter_contract: json!({"schema":"legacy"}),
                    song,
                    attempt: String::new(),
                    checkpoint: Some("state.npz".into()),
                    samples: header["committed"].as_u64().unwrap_or(0),
                    saved_samples: header["committed"].as_u64().unwrap_or(0),
                    group_key: String::new(),
                    capacity: 1,
                    updated: header["updated"].as_f64().unwrap_or_else(now),
                    elapsed: 0.0,
                    intent: None,
                    engine_seq: 0,
                    reserved: false,
                };
                // Existing JSONL events remain in place; importing must not append them again.
                if let Some(line) = fs::read_to_string(directory.join("events.jsonl"))
                    .unwrap_or_default()
                    .lines()
                    .last()
                {
                    let event: Value = serde_json::from_str(line)?;
                    job.elapsed = event["elapsed"].as_f64().unwrap_or(0.0);
                }
                store.register(&job)?;
            }
            let Some(next) = page["next"].as_str() else {
                break;
            };
            cursor = next.into();
        }
        Ok(())
    }
}

fn valid_id(id: &str) -> bool {
    id.len() == 32
        && id
            .bytes()
            .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
}
fn read_json(path: &Path) -> Result<Value> {
    Ok(serde_json::from_slice(&fs::read(path)?)?)
}
fn saved_settings() -> Value {
    acemusic::settings::read()
}
fn write_settings(values: &Value) -> Result<()> {
    Ok(acemusic::settings::merge(values)?)
}

pub fn serve(options: &ArgMatches) -> Result<i32> {
    let mut options = options.clone();
    loop {
        let code = serve_once(&options)?;
        if code != 75 {
            return Ok(code);
        }
        options.remove_one::<String>("out");
        options.remove_one::<String>("models");
    }
}

fn serve_once(options: &ArgMatches) -> Result<i32> {
    // Bind before starting any model process: a duplicate listener must allocate no GPU memory.
    use acemusic::address;
    // A port the user named is taken as given. Without one, the first free port of the
    // default range is taken, so another program on the default port is no obstacle.
    let named = options
        .get_one::<u16>("port")
        .copied()
        .or_else(|| url::Url::parse(&address::from_environment()?).ok()?.port());
    let bind_host = std::env::var("ACEMUSIC_BIND")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "127.0.0.1".to_string());
    let listener = match named {
        Some(port) => std::net::TcpListener::bind((bind_host.as_str(), port)).with_context(|| {
            format!("Port {port} is in use by another program or another ACE Music service")
        })?,
        None => {
            let mut bound = None;
            for port in address::DEFAULT_PORT..address::DEFAULT_PORT + address::PORT_SPAN {
                match std::net::TcpListener::bind((bind_host.as_str(), port)) {
                    Ok(listener) => {
                        bound = Some(listener);
                        break;
                    }
                    Err(_) if address::is_acemusic(&address::url(port)) => bail!(
                        "An ACE Music service is already running at {}",
                        address::url(port)
                    ),
                    Err(_) => {
                        eprintln!("Port {port} is in use by another program; trying the next one")
                    }
                }
            }
            bound.with_context(|| {
                format!(
                    "No free port from {} to {}; choose one with --port",
                    address::DEFAULT_PORT,
                    address::DEFAULT_PORT + address::PORT_SPAN - 1
                )
            })?
        }
    };
    let port = listener.local_addr()?.port();
    listener.set_nonblocking(true)?;
    if let Some(upstream) = options.get_one::<u16>("upstream-port") {
        return proxy::proxy(listener, *upstream);
    }
    // Clients find the port through this announcement, whichever one it became.
    address::announce(port).context("Cannot write the service address")?;
    struct Announced;
    impl Drop for Announced {
        fn drop(&mut self) {
            acemusic::address::withdraw();
        }
    }
    let _announced = Announced;
    let saved = saved_settings();
    let cwd = std::env::current_dir()?;
    let default_root = cwd
        .ancestors()
        .find(|p| p.join("acemusic").is_dir())
        .map(Path::to_path_buf)
        .unwrap_or_else(|| {
            std::env::var_os("XDG_DATA_HOME")
                .map(PathBuf::from)
                .unwrap_or_else(|| crate::service::home().join(".local/share"))
                .join("acemusic")
        });
    let directory = |name: &str, field: &str, default: &str| -> PathBuf {
        let path = options
            .get_one::<String>(name)
            .map(PathBuf::from)
            .or_else(|| saved[field].as_str().map(PathBuf::from))
            .unwrap_or_else(|| default_root.join(default));
        if path.is_absolute() {
            path
        } else {
            cwd.join(path)
        }
    };
    let out = directory("out", "audio", "outputs");
    let models = directory("models", "models", "models");
    let _model_lease = acemusic::fetch::model_read_lease(&models)?;
    fs::create_dir_all(out.join("versions"))?;
    let lock = fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(out.join("service.lock"))?;
    lock.try_lock_exclusive()
        .context("Another service owns this song library")?;
    let store = Store::open(&out.join("versions"))?;
    let mut launch_options = crate::args::launch_options(options)?;
    let given =
        |name: &str| options.value_source(name) == Some(clap::parser::ValueSource::CommandLine);
    let hardware = acemusic::hardware::detect();
    let other = |name: &str, usual: &str| {
        options
            .get_one::<String>(name)
            .is_some_and(|value| value != usual)
    };
    let (loop_depth, depth_source) = launch::core_depth(
        options.get_one::<u8>("loop-depth").copied(),
        std::env::var("ACEMUSIC_LOOP_DEPTH").ok().as_deref(),
        &saved["launch"],
    )?;
    let mut chosen = launch::decide(
        &hardware,
        &launch::Flags {
            precision: options
                .get_one::<String>("precision")
                .and_then(|text| acemusic::plan::Precision::parse(text)),
            target: options.get_one::<String>("target").map(PathBuf::from),
            explicit_drafter: given("drafter"),
            music_drafter_target: saved["music_drafter_target"].as_str().map(PathBuf::from),
            staged: options.get_flag("staged"),
            kv_cache: given("kv-cache-memory-bytes"),
            gpu_memory_utilization: given("gpu-memory-utilization"),
            // The plan describes MLX on Apple silicon, and elsewhere vLLM with the PyTorch
            // audio models.
            other_runtime: given("commands")
                || if hardware.unified_memory {
                    other("backend", "mlx") || other("lm-backend", "mlx")
                } else {
                    given("bits") || other("backend", "pytorch") || other("lm-backend", "vllm")
                },
        },
        &saved["launch"],
        &models,
        &|name| std::env::var(name).ok(),
    );
    chosen
        .environment
        .push(("ACEMUSIC_LOOP_DEPTH".into(), loop_depth.to_string()));
    chosen.report["loop_depth"] = json!(loop_depth);
    chosen.report["loop_depth_source"] = json!(depth_source);
    chosen.report["saved"] = saved["launch"].clone();
    launch_options["loop-depth"] = json!(loop_depth.to_string());
    eprintln!("{}", launch::summary(&chosen.report));
    for note in chosen.report["notes"].as_array().into_iter().flatten() {
        eprintln!("  {}", note.as_str().unwrap_or_default());
    }
    let staged = chosen.staged;
    for (name, path) in [("models", &models), ("out", &out)] {
        launch_options[name] =
            json!(crate::service::canonical(path).unwrap_or_else(|_| path.clone()));
    }
    launch_options["staged"] = json!(staged.to_string());
    launch_options["fixed-window"] = json!("true");
    let app = Arc::new(App {
        launch_options,
        launch: chosen.report,
        startup_models: Mutex::new(Vec::new()),
        startup_warmup: Mutex::new(json!({})),
        hardware: Mutex::new(Value::Null),
        root: out.join("versions"),
        store: Mutex::new(store),
        profiles: Mutex::new(profile::Profiles::open(out.join("profiles"))?),
        profile_thread: Mutex::new(None),
        engine: OnceLock::new(),
        info: Mutex::new(json!({"readiness":"warming"})),
        settings: Mutex::new(json!({"models":models,"audio":out})),
        admission: Mutex::new(()),
        assigned: AtomicBool::new(false),
        assigned_jobs: Mutex::new(Vec::new()),
        closing: AtomicBool::new(false),
        restart: AtomicBool::new(false),
    });
    let mut arguments = vec![
        "--out".into(),
        out.to_string_lossy().into(),
        "--models".into(),
        models.to_string_lossy().into(),
        "--fixed-window".into(),
    ];
    for name in [
        "target",
        "drafter",
        "dit",
        "decoder",
        "backend",
        "lm-backend",
        "bits",
        "draft-text",
        "draft-music",
        "audio-device",
        "lm-device",
        "ar-python",
        "audio-python",
        "commands",
    ] {
        if let Some(value) = options.get_one::<String>(name) {
            arguments.extend([format!("--{name}"), value.clone()]);
        }
    }
    if let Some(value) = options.get_one::<u64>("kv-cache-memory-bytes") {
        arguments.extend(["--kv-cache-memory-bytes".into(), value.to_string()]);
    }
    if let Some(value) = options.get_one::<f64>("gpu-memory-utilization") {
        arguments.extend(["--gpu-memory-utilization".into(), value.to_string()]);
    }
    arguments.extend(chosen.arguments);
    if staged {
        arguments.push("--staged".into());
    }
    let weak = Arc::downgrade(&app);
    let engine = Engine::spawn(&arguments, &chosen.environment, move |fact| {
        if let Some(app) = weak.upgrade() {
            app.fact(fact);
        }
    })?;
    app.engine
        .set(engine)
        .map_err(|_| anyhow::anyhow!("Engine already set"))?;
    let hello = app.engine().call("hello", json!({}))?;
    if hello["protocol"] != 1 {
        bail!("Incompatible model executor");
    }
    {
        let mut info = app.info.lock().unwrap();
        if info.as_object().is_some_and(|fields| fields.len() == 1) {
            *info = hello["info"].clone();
        }
    }
    app.import()?;
    let scheduler_app = app.clone();
    let scheduler = std::thread::spawn(move || {
        while !scheduler_app.closing.load(Ordering::Acquire) {
            if let Err(error) = scheduler_app.dispatch() {
                eprintln!("Dispatch: {error:#}");
            }
            std::thread::sleep(Duration::from_millis(50));
        }
    });
    eprintln!("acemusic Rust service at {}", address::url(port));
    let result = api::serve(listener, app.clone());
    app.closing.store(true, Ordering::Release);
    let _ = scheduler.join();
    app.engine().shutdown();
    if let Some(handle) = app.profile_thread.lock().unwrap().take() {
        let _ = handle.join();
    }
    result?;
    Ok(if app.restart.load(Ordering::Acquire) {
        75
    } else {
        0
    })
}
