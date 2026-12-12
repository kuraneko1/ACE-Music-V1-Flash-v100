//! The public command contract. Background start and foreground serve share model flags.
use clap::{Arg, ArgAction, ArgGroup, ArgMatches, Command, value_parser};

fn text(name: &'static str, help: &'static str) -> Arg {
    Arg::new(name).long(name).help(help)
}

fn flag(name: &'static str, help: &'static str) -> Arg {
    text(name, help).action(ArgAction::SetTrue)
}

fn client(name: &'static str, help: &'static str) -> Command {
    Command::new(name)
        .about(help)
        .arg(flag("json", "Print one JSON result"))
        .arg(flag("quiet", "Suppress progress on stderr").short('q'))
}

fn song(required: bool) -> Arg {
    Arg::new("song")
        .required(required)
        .help("Song ID, unique ID prefix or exact title")
}

fn lyrics(command: Command) -> Command {
    command
        .arg(text("lyrics", "Lyrics text"))
        .arg(text("lyrics-file", "UTF-8 lyrics file; '-' reads stdin"))
}

fn audio(command: Command) -> Command {
    command
        .arg(text(
            "score-output",
            "Score file; defaults to the audio filename with a score extension",
        ))
        .arg(
            text(
                "score-format",
                "Score export format; defaults to score extension, otherwise abc",
            )
            .value_parser(["abc", "midi", "musicxml"]),
        )
        .arg(text("output", "Audio file; '-' writes binary stdout").short('o'))
        .arg(
            text(
                "format",
                "Audio format; defaults to output extension, otherwise flac",
            )
            .value_parser(["flac", "mp3", "wav"]),
        )
}

fn service_options(command: Command) -> Command {
    let mut serve = command
        .after_help("Native Rust HTTP service, queue and library. Set ACEMUSIC_PYTHON to the existing model environment. Inference and hyperparameters remain in Python.")
        .arg(text("port", "Listen port; defaults to ACEMUSIC_HOST's, else the first free one from 23765").value_parser(value_parser!(u16)))
        .arg(text("backend", "Audio backend; cpp renders audio in C++").value_parser(["mlx", "pytorch", "cpp"]))
        .arg(text("lm-backend", "Language model runtime; vLLM where installed, else the captured-graph runtime on an AMD GPU")
            .value_parser(["mlx", "vllm", "transformers", "cpp", "nanovllm"]))
        .arg(text("loop-depth", "Recurrent-block passes per token: 1, 2 (default), or 3")
            .value_parser(value_parser!(u8).range(1..=3)))
        .arg(text("bits", "LM precision: MLX, C++ and the captured-graph runtime default to 4; the captured-graph runtime follows a compressed-tensors checkpoint instead, when the model directory holds one; vLLM loads the compressed-tensors checkpoint of that width (--target, or MODELS/lm-int4 / lm-int8)").value_parser(["4", "8", "16"]))
        .arg(text(
            "draft-text",
            "Draft proposals per round for text tokens; 0 disables drafting",
        ))
        .arg(text(
            "draft-music",
            "Draft proposals per round for music tokens; 0 disables drafting",
        ))
        .arg(
            text("precision", "vLLM language model precision; defaults to the choice for this GPU")
                .value_parser(["bf16", "int8", "int4", "fp8", "mxfp8"])
                .conflicts_with_all(["target", "bits"]),
        )
        .arg(flag("staged", "Unload LM before audio inference; disables streaming overlap"))
        .arg(flag("fixed-window", "Use fixed 768-frame audio workers (already enabled)"));
    for (name, help) in [
        (
            "models",
            "Directory containing lm/, drafter/, dit/ and decoder/",
        ),
        ("target", "Language model directory override"),
        ("drafter", "Compatible DSpark draft model directory"),
        ("dit", "DiT model directory override"),
        ("decoder", "Audio decoder directory override"),
        ("out", "Audio and song-library directory"),
        ("audio-device", "PyTorch device, e.g. cuda, mps or cpu"),
        (
            "lm-device",
            "LM worker device (cpp, nanovllm, transformers), e.g. cuda, CUDA0, mps or cpu",
        ),
        ("ar-python", "Python interpreter for the LM worker"),
        ("audio-python", "Python interpreter for audio workers"),
        ("commands", "JSON file with custom worker commands"),
    ] {
        serve = serve.arg(text(name, help));
    }
    serve = serve
        .arg(
            text(
                "kv-cache-memory-bytes",
                "vLLM KV cache budget (default: sized to the GPU)",
            )
            .value_parser(value_parser!(u64)),
        )
        .arg(
            text("gpu-memory-utilization", "vLLM startup free-memory share")
                .value_parser(value_parser!(f64)),
        );

    serve
}

/// Explicit launch options shared by the background launcher and the service.
/// Keep values as strings so the parser remains the single source of flag types.
pub fn launch_options(options: &ArgMatches) -> anyhow::Result<serde_json::Value> {
    let mut values = serde_json::Map::new();
    for argument in service_options(Command::new("start")).get_arguments() {
        let name = argument.get_id().as_str();
        if name == "port"
            || options.value_source(name) != Some(clap::parser::ValueSource::CommandLine)
        {
            continue;
        }
        if let Some(raw) = options.get_raw(name).and_then(|mut values| values.next()) {
            let mut value = raw.to_string_lossy().into_owned();
            if matches!(
                name,
                "models" | "out" | "target" | "drafter" | "dit" | "decoder" | "commands"
            ) || (matches!(name, "ar-python" | "audio-python")
                && std::path::Path::new(&value).components().count() > 1)
            {
                let path = std::path::absolute(&value)?;
                value = crate::service::canonical(&path)
                    .unwrap_or(path)
                    .to_string_lossy()
                    .into_owned();
            }
            values.insert(name.into(), serde_json::Value::String(value));
        }
    }
    Ok(serde_json::Value::Object(values))
}

fn model_source(command: Command) -> Command {
    command
        .arg(text(
            "models",
            "Folder to download into; defaults to the saved models folder",
        ))
        .arg(
            text(
                "source",
                "Where to download from; auto takes Hugging Face when it answers, else ModelScope",
            )
            .value_parser(["auto", "huggingface", "modelscope"])
            .default_value("auto"),
        )
        .arg(
            text(
                "precision",
                "Language model precision instead of the choice for this GPU",
            )
            .value_parser(["bf16", "int8", "int4", "fp8", "mxfp8"]),
        )
}

pub fn parser() -> Command {
    let serve =
        service_options(Command::new("serve").about("Run the resident service in the foreground"))
            .arg(
                text("upstream-port", "Proxy an existing loopback tunnel")
                    .value_parser(value_parser!(u16))
                    .conflicts_with("loop-depth"),
            )
            .group(ArgGroup::new("service-mode").args(["commands", "upstream-port"]));
    let start = service_options(client(
        "start",
        "Start in the background and wait for models to be ready",
    ))
    .after_help(concat!(
        "Always starts a detached background service; this client waits for model readiness. ",
        "Ctrl-C only ends the wait. Use `acemusic serve` for foreground logs and Ctrl-C shutdown. ",
        "Use `acemusic service stop` to close either mode. ",
        "Startup flags apply to this launch, not future defaults.",
    ));
    let service = Command::new("service")
        .about("Start or stop the resident model service")
        .subcommand_required(true)
        .arg_required_else_help(true)
        .subcommand(start)
        .subcommand(client("stop", "Stop the service and release model memory"));

    let run = audio(lyrics(client("run", "Make a song and save its audio")))
        .arg(Arg::new("description").help("Style, instruments, mood, voice and tempo"))
        .arg(text(
            "example",
            "Built-in example number or saved prompt ID",
        ))
        .arg(
            text(
                "duration",
                "Seconds, capped at 600 (model decides when omitted)",
            )
            .allow_negative_numbers(true)
            .value_parser(value_parser!(f64)),
        )
        .arg(
            text(
                "seed",
                "Sampling seed; replay also depends on backend and concurrency",
            )
            .allow_negative_numbers(true)
            .value_parser(value_parser!(i64)),
        )
        .arg(flag("abc", "Write an ABC score before the music"))
        .arg(text("score", "ABC file to follow"))
        .arg(text("cover", "Library song or audio file to cover"))
        .arg(flag("whole-song", "Render once after all music tokens"))
        .arg(
            text(
                "concurrency",
                "Allow grouping with other requests; does not create N songs",
            )
            .value_parser(value_parser!(u8).range(1..=4)),
        );

    Command::new("acemusic")
        .about("ACE Music V1 Flash: songs on this computer")
        .disable_help_subcommand(true)
        .disable_version_flag(true)
        .arg(Arg::new("version").long("version").short('V').action(ArgAction::SetTrue))
        .after_help("ACEMUSIC_HOST selects the service. ps only checks status. Built-in examples work offline.")
        .subcommand(model_source(client("setup", "Prepare the shared Python environment with uv; does not start models"))
            .arg(flag("with-drafter", "Enable DSpark for the selected LM; prepare the vLLM music drafter locally")))
        .subcommand(client("hardware", "Show this computer's GPU and the launch configuration chosen for it"))
        .subcommand(model_source(client("download", "Download the model files this computer's configuration loads"))
            .arg(flag("dry-run", "Show what would be downloaded and stop")))
        .subcommand(serve).subcommand(service).subcommand(run)
        .subcommand(client("profile", "Benchmark four fixed songs on the selected backend")
            .arg(flag("yes", "Start without the interactive Run prompt").conflicts_with_all(["list","show"]))
            .arg(text("samples", "Comma-separated sample IDs, e.g. 01,03,07,10").conflicts_with_all(["list","show","full"]))
            .arg(text("device", "Device ID from the profile options").conflicts_with_all(["list","show","full"]))
            .arg(text("bits", "Comma-separated LM precisions: 4,8,16").conflicts_with_all(["list","show","full"]))
            .arg(text("mode", "Comma-separated audio modes: stream,whole").conflicts_with_all(["list","show","full"]))
            .arg(text("concurrency", "Comma-separated AR levels: 1,2,4").conflicts_with_all(["list","show","full"]))
            .arg(flag("full", "Compare precisions, streaming and AR concurrency on that backend").conflicts_with_all(["show","list"]))
            .arg(flag("list", "List saved performance reports").conflicts_with_all(["show","output","compare"]))
            .arg(text("show", "Read a report by ID, 'latest', or the bundled 'reference'"))
            .arg(text("compare", "Compare the resulting report with a saved report ID"))
            .arg(text("output", "Write the complete report as Markdown (.md) or JSON").short('o')))
        .subcommand(client("examples", "List built-in or saved example prompts")
            .arg(text("language", "Language code, or instrumental"))
            .arg(text("style", "Match part of a style or family"))
            .arg(flag("mine", "List saved prompts")))
        .subcommand(lyrics(client("prompt", "Save or delete a reusable prompt"))
            .arg(Arg::new("action").required(true).value_parser(["save", "rm"]))
            .arg(Arg::new("value").required(true).help("Description to save or prompt ID to delete"))
            .arg(text("name", "Prompt name")).arg(text("language", "Language label"))
            .arg(text("style", "Style label")))
        .subcommand(client("list", "List the song library")
            .arg(text("limit", "Maximum rows; 0 for all").default_value("20").value_parser(value_parser!(usize))))
        .subcommand(client("show", "Show song details, lyrics and score").arg(song(true))
            .arg(flag("score", "Print only the ABC score"))
            .arg(flag("lyrics", "Print only the lyrics"))
            .arg(flag("caption", "Print only the description"))
            .group(ArgGroup::new("field").args(["score", "lyrics", "caption"])))
        .subcommand(client("score", "Read, transcribe or export a song's score").arg(song(true))
            .arg(text("output", "Score file; '-' writes the score to stdout").short('o'))
            .arg(text("format", "Score format; defaults to output extension, otherwise abc")
                .value_parser(["abc", "midi", "musicxml"])))
        .subcommand(client("ps", "Show model and task status without starting models"))
        .subcommand(client("pause", "Pause a generation from another terminal or script; keep models loaded").arg(song(false)))
        .subcommand(client("stop", "Stop a song; keep models loaded (use service stop to exit the service)").arg(song(false)))
        .subcommand(audio(client("resume", "Resume a paused song").arg(song(false))))
        .subcommand(audio(client("retake", "Keep a prefix and regenerate the rest").arg(song(true)))
            .arg(text("at", "Seconds to keep").required(true).allow_negative_numbers(true).value_parser(value_parser!(f64)))
            .arg(text("seed", "New sampling seed").allow_negative_numbers(true).value_parser(value_parser!(i64))))
        .subcommand(audio(client("export", "Save a song's audio").arg(song(true))))
        .subcommand(client("upload", "Add an audio file to the library")
            .arg(Arg::new("file").required(true)))
        .subcommand(lyrics(client("edit", "Change song title or uploaded lyrics/description").arg(song(true)))
            .arg(text("title", "Song title")).arg(text("description", "Uploaded song description")))
        .subcommand(client("sheetsage2", "Check or configure SheetSage2")
            .arg(Arg::new("folder").help("Folder containing SheetSage2/, MERT-v2-FullSong/ and .venv/")))
}

#[cfg(test)]
mod tests {
    use super::parser;
    use clap::{ColorChoice, error::ErrorKind};

    #[test]
    fn documented_help_matches_parser_without_running_the_cli() {
        // Exercise clap's actual --help rendering in process. This checks the
        // generated reference without launching acemusic or touching a service.
        let reference = include_str!("../../../../skills/acemusic/references/cli.md");
        let mut commands = vec![String::new()];
        commands.extend(
            parser()
                .get_subcommands()
                .map(|command| command.get_name().to_owned()),
        );
        commands.extend(["service start".into(), "service stop".into()]);
        for command in commands {
            let mut arguments = vec!["acemusic"];
            let section = if !command.is_empty() {
                let name = command.as_str();
                arguments.extend(name.split_whitespace());
                reference
                    .split_once(&format!("## {name}\n"))
                    .expect("documented subcommand")
                    .1
            } else {
                reference
            };
            arguments.push("--help");
            let help = parser()
                .color(ColorChoice::Never)
                .try_get_matches_from(arguments)
                .unwrap_err();
            assert_eq!(help.kind(), ErrorKind::DisplayHelp);
            let block = section.split_once("```text\n").expect("help block").1;
            let expected = block.split_once("\n```").expect("closed help block").0;
            assert_eq!(
                help.to_string().trim_end(),
                expected.trim_end(),
                "help for {command:?}"
            );
        }
    }
}
