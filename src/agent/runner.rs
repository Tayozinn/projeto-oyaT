use std::io::Read;
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

/// Limite máximo de bytes lidos de `stdout`/`stderr` de qualquer subprocesso para conter memória.
pub const MAX_SUBPROCESS_RAW_BYTES: usize = 64 * 1024;

/// Timeout padrão por invocação de ferramenta somente-leitura (`C6`/`C9`).
pub const DEFAULT_TOOL_TIMEOUT: Duration = Duration::from_secs(6);

/// Comando validado pela política (`C7`), pronto para execução direta via `execve`/`CreateProcess`
/// **sem passar por nenhum shell** (`sh`, `bash`, `cmd`, `powershell`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidatedCommand {
    pub program: String,
    pub args: Vec<String>,
}

impl ValidatedCommand {
    pub fn display_command_line(&self) -> String {
        if self.args.is_empty() {
            self.program.clone()
        } else {
            format!("{} {}", self.program, self.args.join(" "))
        }
    }
}

/// Resultado bruto capturado da execução de um [`ValidatedCommand`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RawCommandOutput {
    pub exit_code: Option<i32>,
    pub stdout: String,
    pub stderr: String,
    pub timed_out: bool,
    pub duration_ms: u64,
}

/// Abstração de execução de subprocessos para permitir execução real no Ubuntu/Linux (`RealCommandRunner`)
/// e simulação determinística em testes (`T11`) e no `eval` do agente (`C11`) em qualquer SO.
pub trait CommandRunner: Send + Sync {
    fn run_validated(
        &self,
        cmd: &ValidatedCommand,
        timeout: Duration,
    ) -> Result<RawCommandOutput, String>;
}

/// Executor real do sistema operacional usando `std::process::Command` direto (zero shell),
/// leitura limitada de *pipes* em threads dedicadas e *kill* imediato em caso de timeout.
#[derive(Debug, Default, Clone, Copy)]
pub struct RealCommandRunner;

fn read_bounded<R: Read>(mut reader: R, max_bytes: usize) -> String {
    let mut buf = Vec::new();
    let mut chunk = [0u8; 4096];
    while buf.len() < max_bytes {
        let limit = (max_bytes - buf.len()).min(chunk.len());
        match reader.read(&mut chunk[..limit]) {
            Ok(0) => break,
            Ok(n) => buf.extend_from_slice(&chunk[..n]),
            Err(ref e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => break,
        }
    }
    // Drena eventual excesso sem alocar na memória para evitar SIGPIPE no filho
    while let Ok(n) = reader.read(&mut chunk) {
        if n == 0 {
            break;
        }
    }
    String::from_utf8_lossy(&buf).into_owned()
}

#[cfg(unix)]
mod process_group {
    use std::ffi::c_int;
    use std::os::unix::process::CommandExt;
    use std::process::{Child, Command};

    const SIGKILL: c_int = 9;

    extern "C" {
        fn kill(pid: c_int, sig: c_int) -> c_int;
    }

    /// Coloca o subprocesso filho em seu próprio process group (`pgid == pid`),
    /// garantindo que timeout encerre também eventuais processos netos que herdem pipes.
    pub(super) fn configure(cmd: &mut Command) {
        cmd.process_group(0);
    }

    /// Envia `SIGKILL` ao process group do filho (`-pid`) e depois executa `kill()` + `wait()`.
    pub(super) fn kill_tree(child: &mut Child) {
        if let Ok(pid_c) = c_int::try_from(child.id()) {
            if pid_c > 1 {
                // SAFETY: `kill(-pid, SIGKILL)` atinge exclusivamente o process group criado
                // para este filho via `CommandExt::process_group(0)`; `pid_c > 1` evita PID 0/-1.
                unsafe {
                    let _ = kill(-pid_c, SIGKILL);
                }
            }
        }
        let _ = child.kill();
        let _ = child.wait();
    }
}

#[cfg(not(unix))]
mod process_group {
    use std::process::{Child, Command};

    pub(super) fn configure(_cmd: &mut Command) {}

    pub(super) fn kill_tree(child: &mut Child) {
        let _ = child.kill();
        let _ = child.wait();
    }
}

fn build_command(cmd: &ValidatedCommand) -> Command {
    let mut command = Command::new(&cmd.program);
    command
        .args(&cmd.args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .env("LC_ALL", "C.UTF-8")
        .env("PAGER", "")
        .env("SYSTEMD_PAGER", "");
    process_group::configure(&mut command);
    command
}

impl CommandRunner for RealCommandRunner {
    fn run_validated(
        &self,
        cmd: &ValidatedCommand,
        timeout: Duration,
    ) -> Result<RawCommandOutput, String> {
        let start = Instant::now();
        let mut child = build_command(cmd)
            .spawn()
            .map_err(|e| {
                format!(
                    "Falha ao iniciar binário '{}' no host atual ({}): {}. (Nota: ferramentas Linux como df/ss/systemctl/journalctl exigem execução no Ubuntu/Linux).",
                    cmd.program,
                    std::env::consts::OS,
                    e
                )
            })?;

        let stdout_pipe = child.stdout.take();
        let stderr_pipe = child.stderr.take();

        let out_handle = thread::spawn(move || {
            stdout_pipe
                .map(|p| read_bounded(p, MAX_SUBPROCESS_RAW_BYTES))
                .unwrap_or_default()
        });
        let err_handle = thread::spawn(move || {
            stderr_pipe
                .map(|p| read_bounded(p, MAX_SUBPROCESS_RAW_BYTES))
                .unwrap_or_default()
        });

        let effective_timeout = timeout.max(Duration::from_millis(50));
        let mut timed_out = false;
        let exit_status = loop {
            match child.try_wait() {
                Ok(Some(status)) => break Some(status),
                Ok(None) => {
                    if start.elapsed() >= effective_timeout {
                        timed_out = true;
                        process_group::kill_tree(&mut child);
                        break None;
                    }
                    thread::sleep(Duration::from_millis(15));
                }
                Err(e) => {
                    process_group::kill_tree(&mut child);
                    return Err(format!(
                        "Erro ao aguardar término de '{}': {}",
                        cmd.program, e
                    ));
                }
            }
        };

        let stdout = out_handle.join().unwrap_or_default();
        let stderr = err_handle.join().unwrap_or_default();

        Ok(RawCommandOutput {
            exit_code: exit_status.and_then(|s| s.code()),
            stdout,
            stderr,
            timed_out,
            duration_ms: start.elapsed().as_millis() as u64,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn test_t11_read_bounded_caps_memory_and_drains_rest() {
        let data = vec![b'a'; MAX_SUBPROCESS_RAW_BYTES * 3];
        let out = read_bounded(Cursor::new(data), MAX_SUBPROCESS_RAW_BYTES);
        assert_eq!(out.len(), MAX_SUBPROCESS_RAW_BYTES);
        let small = read_bounded(Cursor::new(b"ok".to_vec()), MAX_SUBPROCESS_RAW_BYTES);
        assert_eq!(small, "ok");
        // Bytes inválidos em UTF-8 não causam pânico.
        let lossy = read_bounded(Cursor::new(vec![0xff, b'a']), 10);
        assert!(lossy.ends_with('a'));
    }

    #[test]
    fn test_t11_display_command_line() {
        let c = ValidatedCommand {
            program: "df".into(),
            args: vec!["-h".into(), "/".into()],
        };
        assert_eq!(c.display_command_line(), "df -h /");
        let bare = ValidatedCommand {
            program: "uptime".into(),
            args: vec![],
        };
        assert_eq!(bare.display_command_line(), "uptime");
    }

    #[test]
    fn test_t11_real_runner_reports_missing_binary_with_context() {
        let cmd = ValidatedCommand {
            program: "servermind_binario_que_nao_existe_xyz".into(),
            args: vec![],
        };
        let err = RealCommandRunner
            .run_validated(&cmd, Duration::from_secs(1))
            .unwrap_err();
        assert!(err.contains("Falha ao iniciar binário"), "{}", err);
    }

    #[test]
    fn test_t11_real_runner_does_not_interpret_shell_metacharacters() {
        // Sem shell: `;` e `$(...)` chegam ao programa como texto literal (só em Linux/Unix).
        #[cfg(unix)]
        {
            let cmd = ValidatedCommand {
                program: "echo".into(),
                args: vec!["a; echo PWNED $(id)".into()],
            };
            let out = RealCommandRunner
                .run_validated(&cmd, Duration::from_secs(5))
                .unwrap();
            assert_eq!(out.exit_code, Some(0));
            assert_eq!(out.stdout.trim(), "a; echo PWNED $(id)");
            assert!(!out.timed_out);
        }
    }

    #[test]
    fn test_t11_real_runner_kills_on_timeout() {
        #[cfg(unix)]
        {
            let cmd = ValidatedCommand {
                program: "sleep".into(),
                args: vec!["5".into()],
            };
            let start = Instant::now();
            let out = RealCommandRunner
                .run_validated(&cmd, Duration::from_millis(200))
                .unwrap();
            assert!(out.timed_out);
            assert_eq!(out.exit_code, None);
            assert!(
                start.elapsed() < Duration::from_secs(4),
                "não matou o processo"
            );
        }
    }

    #[test]
    fn test_t11_real_runner_limits_output_size() {
        #[cfg(unix)]
        {
            let cmd = ValidatedCommand {
                program: "head".into(),
                args: vec!["-c".into(), "300000".into(), "/dev/zero".into()],
            };
            let out = RealCommandRunner
                .run_validated(&cmd, Duration::from_secs(5))
                .unwrap();
            assert!(out.stdout.len() <= MAX_SUBPROCESS_RAW_BYTES);
        }
    }

    #[test]
    fn test_h4_build_command_disables_pager_and_sets_utf8_locale() {
        let cmd = ValidatedCommand {
            program: "df".into(),
            args: vec!["-hT".into()],
        };
        let built = build_command(&cmd);
        let envs: Vec<(String, Option<String>)> = built
            .get_envs()
            .map(|(k, v)| {
                (
                    k.to_string_lossy().into_owned(),
                    v.map(|val| val.to_string_lossy().into_owned()),
                )
            })
            .collect();
        assert!(envs.contains(&("PAGER".to_string(), Some(String::new()))));
        assert!(envs.contains(&("SYSTEMD_PAGER".to_string(), Some(String::new()))));
        assert!(envs.contains(&("LC_ALL".to_string(), Some("C.UTF-8".to_string()))));
    }

    #[test]
    fn test_h4_real_runner_timeout_kills_descendant_holding_stdout() {
        // Valida exclusivamente em Linux/Unix que `process_group(0)` + `kill(-pid, SIGKILL)`
        // encerra processos netos que herdaram stdout, evitando trava indefinida em `join()`.
        #[cfg(unix)]
        {
            let cmd = ValidatedCommand {
                program: "sh".into(),
                args: vec!["-c".into(), "sleep 30 & wait".into()],
            };
            let start = Instant::now();
            let out = RealCommandRunner
                .run_validated(&cmd, Duration::from_millis(200))
                .unwrap();
            assert!(out.timed_out);
            assert_eq!(out.exit_code, None);
            assert!(
                start.elapsed() < Duration::from_secs(4),
                "processo neto segurou stdout após timeout ({:?})",
                start.elapsed()
            );
        }
    }
}
