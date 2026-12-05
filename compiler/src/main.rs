use jade::cli;

use clap::{Parser, Subcommand};

// ── CLI definition ────────────────────────────────────────────────────────────

/// The templates `jade new` and `jade init` know. Named to clap so a misspelt
/// one is refused with the list, rather than quietly scaffolding `basic`.
const TEMPLATES: [&str; 2] = ["basic", "llm"];

#[derive(Parser)]
#[command(
    name = "jade",
    version,
    about = "The Jade programming language",
    long_about = "A production-grade language with first-class LLM integration.\n\nQuick start:\n  jade new myapp && cd myapp && jade run"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
// Parsed once per process, so the size of its largest variant costs nothing.
#[allow(clippy::large_enum_variant)]
enum Commands {
    /// Run a Jade file, project entry point, or named script
    ///
    /// With no argument, runs the project entry file (main.jde by default).
    /// If TARGET ends in .jde, runs that file.
    /// Otherwise, runs the named script from jade.toml [scripts].
    Run {
        /// File to run, script name, or omit to run the project entry point
        target: Option<String>,
        /// Arguments passed to the program
        #[arg(last = true)]
        args: Vec<String>,
    },

    /// Type-check a source file without executing it
    Check {
        /// Source file to check
        file: String,
    },

    /// Compile a Jade file to a native binary
    Build {
        /// Source file to compile
        file: Option<String>,
        /// Output binary path (default: input filename without extension)
        #[arg(short, long, value_name = "PATH")]
        output: Option<String>,
        /// Print LLVM IR (`ir`), the typed middle layer (`mir`), this
        /// machine's assembly (`asm`), or the GPU kernels a program that runs a
        /// model carries (`kernels`: PTX on NVIDIA) instead of compiling a binary
        #[arg(short, long = "emit", value_name = "FORMAT")]
        emit: Option<String>,
        /// Removed in Jade 2.0: a Jade package is shared as source
        #[arg(long, hide = true)]
        lib: bool,
    },

    /// Create a new Jade project in a new directory
    New {
        /// Project name (also used as the directory name)
        name: String,
        /// Project template: basic (default) or llm
        #[arg(long, default_value = "basic", value_parser = TEMPLATES)]
        template: String,
    },

    /// Initialize a Jade project in the current directory
    Init {
        /// Project template: basic (default) or llm
        #[arg(long, default_value = "basic", value_parser = TEMPLATES)]
        template: String,
    },

    /// Discover and run test files (test_*.jde or *_test.jde)
    Test {
        /// Only run tests whose name contains this string
        pattern: Option<String>,
        /// Show output from each test file
        #[arg(short, long)]
        verbose: bool,
    },

    /// Format Jade source files
    ///
    /// Works on a single file or all .jde files in a directory (recursively).
    Fmt {
        /// File or directory to format
        path: String,
        /// Exit 1 if any file would be changed (for CI)
        #[arg(long)]
        check: bool,
    },

    /// Show jade environment: version, config, cache, and project info
    Env {
        /// Output as JSON
        #[arg(long)]
        json: bool,
    },

    /// Manage the build cache
    Cache {
        #[command(subcommand)]
        subcommand: CacheCommands,
    },

    /// Manage project dependencies (jade.toml / jade.lock / libs/)
    ///
    /// Distinct from `jade upgrade`, which updates the jade toolchain itself.
    #[command(subcommand)]
    Pkg(PkgCommands),

    /// Upgrade jade to the latest release
    Upgrade,

    /// Reinstall jade, even if it is already the latest version
    ///
    /// Use when an installation is damaged rather than out of date — `upgrade`
    /// stops when it is already current, which is exactly no help then.
    Reinstall {
        /// Also remove ~/.jade first: cache, config, credentials, providers
        #[arg(long)]
        clean: bool,
        /// Do not ask before removing anything
        #[arg(long)]
        yes: bool,
    },

    /// Remove jade from this machine
    Uninstall {
        /// Also remove ~/.jade: cache, config, credentials, providers
        #[arg(long)]
        purge: bool,
        /// Do not ask before removing anything
        #[arg(long)]
        yes: bool,
    },

    /// Run a file directly (backward-compatible shorthand)
    ///
    /// This command is hidden — prefer `jade run <file.jde>`.
    #[command(hide = true, external_subcommand)]
    External(Vec<String>),
}

#[derive(Subcommand)]
enum CacheCommands {
    /// Show cache statistics
    Info,
    /// Remove stale or old cache entries
    Clean {
        /// Also remove entries older than this many days
        #[arg(long, value_name = "DAYS")]
        older_than: Option<u64>,
        /// Show what would be removed without deleting
        #[arg(long)]
        dry_run: bool,
    },
}

#[derive(Subcommand)]
enum PkgCommands {
    /// Add a dependency and install it
    Add {
        /// Name the dependency is imported by (`use <name>`)
        name: String,
        /// A directory holding a Jade source package (a jade.toml) or a Rust
        /// package (a Cargo.toml), relative to the project root
        #[arg(long, value_name = "DIR", conflicts_with_all = ["url", "git"])]
        path: Option<String>,
        /// Download URL of a Jade source package's .tar.gz archive
        #[arg(long, value_name = "URL", conflicts_with = "git")]
        url: Option<String>,
        /// A git repository holding a Jade source package, or with --rust a
        /// Rust package
        #[arg(long, value_name = "URL")]
        git: Option<String>,
        /// The tag of --git to build
        #[arg(long, value_name = "TAG", requires = "git", conflicts_with_all = ["rev", "branch"])]
        tag: Option<String>,
        /// The commit of --git to build
        #[arg(long, value_name = "COMMIT", requires = "git", conflicts_with = "branch")]
        rev: Option<String>,
        /// The branch of --git to build
        #[arg(long, value_name = "BRANCH", requires = "git")]
        branch: Option<String>,
        /// Exact version: required for --url, and with --rust alone, the
        /// crates.io version to build (there are no version ranges)
        #[arg(long, value_name = "VERSION")]
        version: Option<String>,
        /// The dependency is a Rust package. Unneeded for a --path holding a
        /// Cargo.toml, which is recognised
        #[arg(long)]
        rust: bool,
        /// The Rust package's own name, when it is not the dependency's
        #[arg(long, value_name = "NAME")]
        package: Option<String>,
    },
    /// Remove a dependency from jade.toml, jade.lock, and libs/
    Remove { name: String },
    /// Fetch and verify everything jade.lock pins
    Install {
        /// Fail instead of updating jade.lock (use in CI)
        #[arg(long)]
        locked: bool,
    },
    /// Re-resolve dependencies against jade.toml and rewrite jade.lock
    Update {
        /// Only this dependency (default: all)
        name: Option<String>,
    },
    /// List locked dependencies and their install status
    List,
}

// ── Entry point ───────────────────────────────────────────────────────────────

fn main() {
    // `jade run app.jde | head` closes stdout early; without this the print
    // macros panic and dump a Rust backtrace over ordinary shell usage.
    jade::stdio::install_broken_pipe_hook();

    let cli = Cli::parse();

    // Every compiler stage recurses over the source, so the CLI runs on a thread
    // with a stack sized for that. See `COMPILER_STACK_SIZE`.
    std::thread::Builder::new()
        .name("jade-main".to_string())
        .stack_size(jade::frontend::error::COMPILER_STACK_SIZE)
        .spawn(move || run_cli(cli))
        .unwrap_or_else(|e| report_thread_limit(e))
        .join()
        // The panic hook has already printed the message. Saying so a second
        // time from this thread only adds a line of noise; 101 is the code an
        // unjoined panic would have exited with.
        .unwrap_or_else(|_| std::process::exit(101));
}

/// Purpose: This function reports that the main thread could not start and exits.
///
/// Inputs:
/// - `e`: why spawning it failed.
///
/// Outputs: none; it exits with code 1.
fn report_thread_limit(e: std::io::Error) -> ! {
    eprintln!("jade: could not start the main thread: {e}");
    eprintln!("jade: the process is at its thread limit; raise it (ulimit -u).");
    std::process::exit(1);
}

fn run_cli(cli: Cli) {
    match cli.command {
        // ── run ───────────────────────────────────────────────────────────────
        Commands::Run { target: None, args } => {
            cli::run::run_entry(&args);
        }
        Commands::Run { target: Some(ref t), ref args }
            if t.ends_with(".jde") || std::path::Path::new(t).exists() =>
        {
            cli::run::run_file(t, args);
        }
        Commands::Run { target: Some(ref t), .. } => {
            cli::run::run_script(t);
        }

        // ── check ─────────────────────────────────────────────────────────────
        Commands::Check { file } => {
            cli::check::run_check(&file);
        }

        // ── build ─────────────────────────────────────────────────────────────
        Commands::Build { lib: true, .. } => {
            eprintln!("error: `jade build --lib` is gone in Jade 2.0; a Jade package is shared");
            eprintln!("       as source: give its jade.toml a [package] section, and a project");
            eprintln!("       depends on it with `jade pkg add <name> --path <its directory>`");
            std::process::exit(1);
        }
        Commands::Build { file, output, emit, .. } => {
            cli::build::run_build(file.as_deref(), output.as_deref(), emit.as_deref());
        }

        // ── new ──────────────────────────────────────────────────────────────
        Commands::New { name, template } => {
            cli::new::run_new(&name, &template);
        }

        // ── init ─────────────────────────────────────────────────────────────
        Commands::Init { template } => {
            cli::new::run_init(&template);
        }

        // ── test ─────────────────────────────────────────────────────────────
        Commands::Test { pattern, verbose } => {
            cli::test::run_test(pattern.as_deref(), verbose);
        }

        // ── fmt ──────────────────────────────────────────────────────────────
        Commands::Fmt { path, check } => {
            cli::fmt::run_fmt(&path, check);
        }

        // ── env ──────────────────────────────────────────────────────────────
        Commands::Env { json } => {
            cli::env::run_env(json);
        }

        // ── cache ─────────────────────────────────────────────────────────────
        Commands::Cache { subcommand } => match subcommand {
            CacheCommands::Info => cli::cache::run_cache_info(),
            CacheCommands::Clean { older_than, dry_run } => {
                cli::cache::run_cache_clean(older_than, dry_run);
            }
        },

        // ── upgrade ───────────────────────────────────────────────────────────
        Commands::Pkg(subcommand) => match subcommand {
            PkgCommands::Add { name, path, url, git, tag, rev, branch, version, rust, package } => {
                let reference = match (&tag, &rev, &branch) {
                    (Some(t), _, _) => ("tag", t.as_str()),
                    (_, Some(r), _) => ("rev", r.as_str()),
                    (_, _, Some(b)) => ("branch", b.as_str()),
                    _ => ("branch", "main"),
                };
                let git = git.as_deref().map(|url| cli::pkg::GitSource { url, reference });
                cli::pkg::run_add(
                    &name,
                    path.as_deref(),
                    url.as_deref(),
                    git,
                    version.as_deref(),
                    rust,
                    package.as_deref(),
                )
            }
            PkgCommands::Remove { name } => cli::pkg::run_remove(&name),
            PkgCommands::Install { locked } => cli::pkg::run_install(locked),
            PkgCommands::Update { name } => cli::pkg::run_update(name.as_deref()),
            PkgCommands::List => cli::pkg::run_list(),
        },

        Commands::Upgrade => {
            cli::upgrade::run_upgrade();
        }

        Commands::Reinstall { clean, yes } => {
            cli::upgrade::run_reinstall(clean, yes);
        }

        Commands::Uninstall { purge, yes } => {
            cli::upgrade::run_uninstall(purge, yes);
        }

        // ── backward-compat: jade <file.jde> [-v] ────────────────────────────
        Commands::External(args) => {
            let Some(file) = args.first() else {
                eprintln!("error: no file specified");
                std::process::exit(1);
            };
            // check it ends with .jde or the path exists, otherwise show unknown command error
            if !file.ends_with(".jde") && !std::path::Path::new(file).exists() {
                eprintln!("error: unknown command '{}'\n       Run 'jade --help' for usage.", file);
                std::process::exit(1);
            }
            cli::run::run_file(file, &args[1..]);
        }
    }
}
