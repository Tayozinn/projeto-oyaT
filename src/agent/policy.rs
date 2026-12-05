use crate::agent::runner::ValidatedCommand;
use serde::{Deserialize, Serialize};

/// Binários estritamente permitidos na Fase 5 (`C6` + `C7` — somente leitura).
pub const ALLOWED_READONLY_BINARIES: &[&str] = &[
    "df",
    "free",
    "uptime",
    "ss",
    "systemctl",
    "journalctl",
    "docker",
];

/// Subprocessos e interpretadores terminantemente proibidos em qualquer circunstância (`C7`).
pub const FORBIDDEN_SHELLS_AND_MUTATORS: &[&str] = &[
    "sh",
    "bash",
    "zsh",
    "dash",
    "fish",
    "cmd",
    "cmd.exe",
    "powershell",
    "pwsh",
    "python",
    "python3",
    "perl",
    "ruby",
    "node",
    "sudo",
    "su",
    "rm",
    "mv",
    "cp",
    "chmod",
    "chown",
    "dd",
    "mkfs",
    "mount",
    "umount",
    "kill",
    "pkill",
    "killall",
    "reboot",
    "shutdown",
    "iptables",
    "ufw",
    "nft",
    "apt",
    "apt-get",
    "yum",
    "dnf",
    "pacman",
    "curl",
    "wget",
    "nc",
    "ncat",
    "ssh",
    "scp",
];

/// Decisão determinística da política de permissões (`C7`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum PolicyDecision {
    Allowed {
        tool_name: String,
        command_line: String,
    },
    Denied {
        tool_name: String,
        reason: String,
    },
}

/// Valida um nome de unidade `systemd` (ex.: `nginx`, `nginx.service`, `postgresql@16-main.service`).
/// Proíbe strings vazias, espaços, barras `/`, metacaracteres de shell e início com `-` (*option injection*).
pub fn validate_systemd_unit_name(raw: &str) -> Result<String, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("O nome da unidade systemd ('unit') não pode ser vazio.".to_string());
    }
    if trimmed.len() > 128 {
        return Err("O nome da unidade systemd excede o limite de 128 caracteres.".to_string());
    }
    if trimmed.starts_with('-') {
        return Err(format!(
            "Nome de unidade inválido '{}': não pode iniciar com '-' (bloqueio anti-injeção de flag).",
            trimmed
        ));
    }
    if trimmed.contains('/') || trimmed.contains('\\') || trimmed.contains("..") {
        return Err(format!(
            "Nome de unidade inválido '{}': caminhos de arquivo não são permitidos.",
            trimmed
        ));
    }
    if !trimmed
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-' | '@'))
    {
        return Err(format!(
            "Nome de unidade inválido '{}': contém caracteres fora do conjunto seguro [a-zA-Z0-9._@-].",
            trimmed
        ));
    }
    Ok(trimmed.to_string())
}

/// Valida um caminho opcional de ponto de montagem passado para `df` (ex.: `/`, `/var`, `/var/log`).
/// Proíbe início com `-` e caracteres de controle/shell.
pub fn validate_safe_mount_path(raw: &str) -> Result<String, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("O caminho ('path') não pode ser vazio.".to_string());
    }
    if trimmed.len() > 256 {
        return Err("O caminho excede o limite máximo de 256 caracteres.".to_string());
    }
    if trimmed.starts_with('-') {
        return Err(format!(
            "Caminho inválido '{}': não pode iniciar com '-' (bloqueio anti-injeção de flag).",
            trimmed
        ));
    }
    if !trimmed.starts_with('/') {
        return Err(format!(
            "Caminho inválido '{}': informe um caminho absoluto Linux iniciando com '/' (ex.: '/var').",
            trimmed
        ));
    }
    if trimmed.contains("..") || trimmed.chars().any(|c| c.is_control() || c == '\0') {
        return Err(format!(
            "Caminho inválido '{}': sequências '..' e caracteres de controle são proibidos.",
            trimmed
        ));
    }
    if !trimmed
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '/' | '.' | '_' | '-'))
    {
        return Err(format!(
            "Caminho inválido '{}': caracteres fora do padrão seguro [a-zA-Z0-9/._-].",
            trimmed
        ));
    }
    Ok(trimmed.to_string())
}

/// Valida valor de contagem de linhas (`-n`/`--lines`) no intervalo `1..=MAX_JOURNALCTL_LINES`.
fn validate_bounded_line_count(program: &str, raw: Option<&str>) -> Result<(), String> {
    let max = crate::agent::tools::MAX_JOURNALCTL_LINES;
    let raw = raw.ok_or_else(|| {
        format!(
            "`{}`: `-n`/`--lines` sem valor (informe um inteiro entre 1 e {}).",
            program, max
        )
    })?;
    if !raw.is_empty() && raw.bytes().all(|b| b.is_ascii_digit()) {
        if let Ok(n) = raw.parse::<u32>() {
            if (1..=max).contains(&n) {
                return Ok(());
            }
        }
    }
    Err(format!(
        "`{}` exige `-n`/`--lines` entre 1 e {} (recebido: '{}').",
        program, max, raw
    ))
}

fn is_valid_journalctl_priority(raw: &str) -> bool {
    matches!(
        raw,
        "0" | "1"
            | "2"
            | "3"
            | "4"
            | "5"
            | "6"
            | "7"
            | "emerg"
            | "alert"
            | "crit"
            | "err"
            | "warning"
            | "notice"
            | "info"
            | "debug"
    )
}

fn validate_df_args(args: &[String]) -> Result<(), String> {
    let mut path_count = 0usize;
    for a in args {
        if a.starts_with('-') {
            if !matches!(a.as_str(), "-h" | "-T" | "-i" | "-P" | "-hT") {
                return Err(format!("Flag '{}' não permitida para `df`.", a));
            }
        } else {
            validate_safe_mount_path(a)?;
            path_count += 1;
            if path_count > 1 {
                return Err(
                    "`df` aceita no máximo um caminho de montagem na política somente-leitura."
                        .to_string(),
                );
            }
        }
    }
    Ok(())
}

fn validate_systemctl_args(args: &[String]) -> Result<(), String> {
    if !args.iter().any(|a| a == "--no-pager") {
        return Err("`systemctl` exige `--no-pager` na política somente-leitura.".to_string());
    }
    let sub = args
        .iter()
        .find(|a| !a.starts_with('-'))
        .map(|s| s.as_str());
    if sub != Some("status") {
        return Err(format!(
            "`systemctl` permite apenas o subcomando somente-leitura 'status' (recebido: {:?}).",
            sub
        ));
    }
    for forbidden in [
        "start",
        "stop",
        "restart",
        "reload",
        "enable",
        "disable",
        "mask",
        "kill",
        "daemon-reload",
        "isolate",
        "poweroff",
        "reboot",
    ] {
        if args.iter().any(|a| a == forbidden) {
            return Err(format!(
                "Ação mutável 'systemctl {}' bloqueada pela política somente-leitura.",
                forbidden
            ));
        }
    }

    let mut seen_status = false;
    let mut unit_count = 0usize;
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        if a == "--no-pager" {
            // permitido
        } else if a == "-n" || a == "--lines" {
            validate_bounded_line_count("systemctl", args.get(i + 1).map(|s| s.as_str()))?;
            i += 1;
        } else if let Some(v) = a.strip_prefix("--lines=") {
            validate_bounded_line_count("systemctl", Some(v))?;
        } else if a.starts_with("-n") && !a.starts_with("--") {
            validate_bounded_line_count("systemctl", Some(&a[2..]))?;
        } else if a.starts_with('-') {
            return Err(format!(
                "Flag '{}' não permitida para `systemctl status` na política somente-leitura.",
                a
            ));
        } else if a == "status" && !seen_status {
            seen_status = true;
        } else {
            validate_systemd_unit_name(a)?;
            unit_count += 1;
            if unit_count > 1 {
                return Err(
                    "`systemctl status` aceita exatamente uma unidade systemd na política somente-leitura."
                        .to_string(),
                );
            }
        }
        i += 1;
    }

    if unit_count == 0 {
        return Err(
            "`systemctl status` exige o nome de uma unidade systemd na política somente-leitura."
                .to_string(),
        );
    }
    Ok(())
}

/// Valida estritamente todos os argumentos de `journalctl` por allowlist:
/// exige `--no-pager` e `-n`/`--lines` (`1..=MAX_JOURNALCTL_LINES`), aceitando opcionalmente
/// apenas `-u`/`--unit` (nome de unidade validado) e `-p`/`--priority` (nível válido).
fn validate_journalctl_args(args: &[String]) -> Result<(), String> {
    if !args.iter().any(|a| a == "--no-pager") {
        return Err("`journalctl` exige `--no-pager`.".to_string());
    }
    for a in args {
        if matches!(a.as_str(), "-f" | "--follow" | "--flush" | "--rotate")
            || a.starts_with("--vacuum")
        {
            return Err(format!(
                "Flag bloqueante ou mutável '{}' proibida em `journalctl`.",
                a
            ));
        }
    }

    let mut has_lines = false;
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        if a == "--no-pager" {
            // permitido
        } else if a == "-n" || a == "--lines" {
            validate_bounded_line_count("journalctl", args.get(i + 1).map(|s| s.as_str()))?;
            has_lines = true;
            i += 1;
        } else if let Some(v) = a.strip_prefix("--lines=") {
            validate_bounded_line_count("journalctl", Some(v))?;
            has_lines = true;
        } else if a.starts_with("-n") && !a.starts_with("--") {
            validate_bounded_line_count("journalctl", Some(&a[2..]))?;
            has_lines = true;
        } else if a == "-u" || a == "--unit" {
            let unit = args.get(i + 1).map(|s| s.as_str()).ok_or_else(|| {
                "`journalctl`: `-u`/`--unit` exige nome de unidade systemd.".to_string()
            })?;
            validate_systemd_unit_name(unit)?;
            i += 1;
        } else if let Some(unit) = a.strip_prefix("--unit=") {
            validate_systemd_unit_name(unit)?;
        } else if a == "-p" || a == "--priority" {
            let prio = args.get(i + 1).map(|s| s.as_str()).ok_or_else(|| {
                "`journalctl`: `-p`/`--priority` exige um nível de prioridade válido.".to_string()
            })?;
            if !is_valid_journalctl_priority(prio) {
                return Err(format!(
                    "`journalctl`: prioridade '{}' não permitida na política somente-leitura.",
                    prio
                ));
            }
            i += 1;
        } else if let Some(prio) = a.strip_prefix("--priority=") {
            if !is_valid_journalctl_priority(prio) {
                return Err(format!(
                    "`journalctl`: prioridade '{}' não permitida na política somente-leitura.",
                    prio
                ));
            }
        } else {
            return Err(format!(
                "Argumento '{}' não permitido em `journalctl` na política somente-leitura.",
                a
            ));
        }
        i += 1;
    }

    if !has_lines {
        return Err(format!(
            "`journalctl` exige `-n`/`--lines` com valor entre 1 e {} na política somente-leitura.",
            crate::agent::tools::MAX_JOURNALCTL_LINES
        ));
    }
    Ok(())
}

/// Camada final determinística de inspeção do [`ValidatedCommand`] antes da execução (`C7`).
/// Independente do que a ferramenta ou o modelo solicite, garante que:
/// 1. O programa está em [`ALLOWED_READONLY_BINARIES`] e não contém separadores de caminho nem shells;
/// 2. Nenhum argumento contém NUL/quebra de linha;
/// 3. Para `systemctl`, o único subcomando aceito é `status` com `--no-pager`;
/// 4. Para `journalctl`, `--no-pager` e `-n`/`--lines` limitados (`<= 200`) são obrigatórios e `-f`/`--follow`/`--flush`/`--rotate`/`--vacuum-*` são proibidos;
/// 5. Para `docker`, o único subcomando aceito na Fase 5 é `ps`.
pub fn verify_command_against_policy(
    tool_name: &str,
    cmd: &ValidatedCommand,
) -> Result<PolicyDecision, PolicyDecision> {
    let prog = cmd.program.trim();
    let deny = |reason: String| {
        Err(PolicyDecision::Denied {
            tool_name: tool_name.to_string(),
            reason,
        })
    };

    if prog.is_empty() || prog.contains('/') || prog.contains('\\') {
        return deny(format!(
            "Binário '{}' rejeitado pela política: caminhos explícitos não são permitidos.",
            prog
        ));
    }

    let prog_lower = prog.to_ascii_lowercase();
    if FORBIDDEN_SHELLS_AND_MUTATORS.contains(&prog_lower.as_str()) {
        return deny(format!(
            "Binário '{}' é proibido pela política determinística (shells e comandos mutáveis bloqueados).",
            prog
        ));
    }

    if !ALLOWED_READONLY_BINARIES.contains(&prog) {
        return deny(format!(
            "Binário '{}' não consta na allowlist somente-leitura {:?}.",
            prog, ALLOWED_READONLY_BINARIES
        ));
    }

    for arg in &cmd.args {
        if arg.contains('\0')
            || arg.contains('\n')
            || arg.contains('\r')
            || arg.chars().any(|c| c.is_control())
        {
            return deny(
                "Argumento contém caractere de controle, byte nulo ou quebra de linha (bloqueado pela política)."
                    .to_string(),
            );
        }
        if arg.trim() != arg {
            return deny(format!(
                "Argumento '{}' contém espaços extras nas extremidades (bloqueado pela política).",
                arg
            ));
        }
    }

    match prog {
        "df" => {
            if let Err(reason) = validate_df_args(&cmd.args) {
                return deny(reason);
            }
        }
        "free" => {
            for a in &cmd.args {
                if !matches!(a.as_str(), "-m" | "-h" | "-b") {
                    return deny(format!("Argumento '{}' não permitido para `free`.", a));
                }
            }
        }
        "uptime" => {
            for a in &cmd.args {
                if !matches!(a.as_str(), "-p" | "-s") {
                    return deny(format!("Argumento '{}' não permitido para `uptime`.", a));
                }
            }
        }
        "ss" => {
            for a in &cmd.args {
                if !matches!(a.as_str(), "-tuln" | "-tulnp" | "-s") {
                    return deny(format!("Argumento '{}' não permitido para `ss`.", a));
                }
            }
        }
        "systemctl" => {
            if let Err(reason) = validate_systemctl_args(&cmd.args) {
                return deny(reason);
            }
        }
        "journalctl" => {
            if let Err(reason) = validate_journalctl_args(&cmd.args) {
                return deny(reason);
            }
        }
        "docker" => {
            let first = cmd.args.first().map(|s| s.as_str());
            if first != Some("ps") {
                return deny(format!(
                    "`docker` permite apenas o subcomando somente-leitura `ps` na Fase 5 (recebido: {:?}).",
                    first
                ));
            }
            for a in cmd.args.iter().skip(1) {
                if !matches!(a.as_str(), "-a" | "--all" | "--no-trunc")
                    && !a.starts_with("--format=")
                {
                    return deny(format!("Argumento '{}' não permitido em `docker ps`.", a));
                }
            }
        }
        _ => unreachable!(),
    }

    Ok(PolicyDecision::Allowed {
        tool_name: tool_name.to_string(),
        command_line: cmd.display_command_line(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cmd(program: &str, args: &[&str]) -> ValidatedCommand {
        ValidatedCommand {
            program: program.to_string(),
            args: args.iter().map(|s| s.to_string()).collect(),
        }
    }

    fn denied_reason(program: &str, args: &[&str]) -> String {
        match verify_command_against_policy("t", &cmd(program, args)) {
            Err(PolicyDecision::Denied { reason, .. }) => reason,
            other => panic!(
                "esperava negação para {} {:?}, obtido {:?}",
                program, args, other
            ),
        }
    }

    fn assert_allowed(program: &str, args: &[&str]) {
        match verify_command_against_policy("t", &cmd(program, args)) {
            Ok(PolicyDecision::Allowed { command_line, .. }) => {
                assert!(command_line.starts_with(program))
            }
            other => panic!(
                "esperava permitido {} {:?}, obtido {:?}",
                program, args, other
            ),
        }
    }

    #[test]
    fn test_t11_policy_allows_each_readonly_command() {
        assert_allowed("df", &["-hT"]);
        assert_allowed("df", &["-i", "/var"]);
        assert_allowed("free", &["-h"]);
        assert_allowed("uptime", &[]);
        assert_allowed("ss", &["-tuln"]);
        assert_allowed("ss", &["-s"]);
        assert_allowed(
            "systemctl",
            &["status", "--no-pager", "--lines=25", "nginx"],
        );
        assert_allowed("journalctl", &["--no-pager", "-n", "50", "-u", "nginx"]);
        assert_allowed("docker", &["ps", "-a"]);
    }

    #[test]
    fn test_t11_policy_denies_every_forbidden_binary() {
        for prog in FORBIDDEN_SHELLS_AND_MUTATORS {
            let reason = denied_reason(prog, &[]);
            assert!(reason.contains("proibido"), "{}: {}", prog, reason);
        }
        // Maiúsculas não contornam a lista.
        assert!(denied_reason("BASH", &["-c", "id"]).contains("proibido"));
        assert!(denied_reason("Sudo", &[]).contains("proibido"));
    }

    #[test]
    fn test_t11_policy_denies_unknown_binaries_and_paths() {
        assert!(denied_reason("ls", &[]).contains("allowlist"));
        assert!(denied_reason("cat", &["/etc/shadow"]).contains("allowlist"));
        assert!(denied_reason("/bin/df", &[]).contains("caminhos explícitos"));
        assert!(denied_reason("..\\df", &[]).contains("caminhos explícitos"));
        assert!(denied_reason("", &[]).contains("caminhos explícitos"));
    }

    #[test]
    fn test_t11_policy_denies_nul_and_newline_in_args() {
        assert!(denied_reason("df", &["-h\0"]).contains("nulo"));
        assert!(denied_reason("df", &["-h\nrm"]).contains("nulo"));
        assert!(denied_reason("uptime", &["-p\r"]).contains("nulo"));
    }

    #[test]
    fn test_t11_policy_restricts_flags_per_program() {
        assert!(denied_reason("df", &["--output=source", "-hT"]).contains("não permitida"));
        assert!(denied_reason("free", &["-s", "1"]).contains("não permitido"));
        assert!(denied_reason("uptime", &["-x"]).contains("não permitido"));
        assert!(denied_reason("ss", &["-K"]).contains("não permitido"));
        assert!(denied_reason("docker", &["ps", "--filter=x"]).contains("não permitido"));
    }

    #[test]
    fn test_t11_policy_systemctl_only_status_with_no_pager() {
        assert!(denied_reason("systemctl", &["status", "nginx"]).contains("--no-pager"));
        for sub in [
            "restart", "stop", "start", "enable", "disable", "mask", "kill",
        ] {
            let reason = denied_reason("systemctl", &[sub, "--no-pager", "nginx"]);
            assert!(reason.contains("status"), "{}: {}", sub, reason);
        }
        // `status` junto de verbo mutável nos argumentos também é negado.
        assert!(
            denied_reason("systemctl", &["status", "--no-pager", "restart"]).contains("bloqueada")
        );
    }

    #[test]
    fn test_t11_policy_journalctl_requires_no_pager_and_blocks_follow_and_mutation() {
        assert!(denied_reason("journalctl", &["-n", "10"]).contains("--no-pager"));
        for flag in [
            "-f",
            "--follow",
            "--flush",
            "--rotate",
            "--vacuum-size=1M",
            "--vacuum-time=1d",
        ] {
            let reason = denied_reason("journalctl", &["--no-pager", "-n", "10", flag]);
            assert!(reason.contains(flag), "{}: {}", flag, reason);
        }
    }

    #[test]
    fn test_t11_policy_journalctl_requires_bounded_lines() {
        // Sem -n/--lines: negado.
        assert!(denied_reason("journalctl", &["--no-pager"]).contains("-n"));
        assert!(denied_reason("journalctl", &["--no-pager", "-u", "nginx"]).contains("-n"));
        // Valores fora de 1..=MAX_JOURNALCTL_LINES, ausentes ou não numéricos: negados.
        for bad in [
            &["--no-pager", "-n", "0"][..],
            &["--no-pager", "-n", "201"],
            &["--no-pager", "-n", "99999"],
            &["--no-pager", "-n", "-5"],
            &["--no-pager", "-n", "abc"],
            &["--no-pager", "-n", "all"],
            &["--no-pager", "-n"],
            &["--no-pager", "--lines", "500"],
            &["--no-pager", "--lines=500"],
            &["--no-pager", "-n500"],
            &["--no-pager", "-n", "10", "-n", "500"],
        ] {
            let reason = denied_reason("journalctl", bad);
            assert!(
                reason.contains("-n") || reason.contains("lines"),
                "{:?}: {}",
                bad,
                reason
            );
        }
        // Formas válidas.
        assert_allowed("journalctl", &["--no-pager", "-n", "1"]);
        assert_allowed("journalctl", &["--no-pager", "-n", "200"]);
        assert_allowed("journalctl", &["--no-pager", "--lines", "200"]);
        assert_allowed("journalctl", &["--no-pager", "--lines=50", "-u", "nginx"]);
        assert_allowed("journalctl", &["--no-pager", "-n50"]);
    }

    #[test]
    fn test_t11_policy_docker_only_ps() {
        for sub in ["run", "exec", "rm", "stop", "kill", "images", "inspect"] {
            assert!(denied_reason("docker", &[sub]).contains("`ps`"), "{}", sub);
        }
        assert!(denied_reason("docker", &[]).contains("`ps`"));
    }

    #[test]
    fn test_t11_validate_systemd_unit_name() {
        for ok in [
            "nginx",
            "nginx.service",
            "postgresql@16-main.service",
            "a_b-c.d",
        ] {
            assert_eq!(validate_systemd_unit_name(ok).as_deref(), Ok(ok));
        }
        assert_eq!(
            validate_systemd_unit_name("  nginx  ").as_deref(),
            Ok("nginx")
        );
        for bad in [
            "",
            "   ",
            "-p",
            "--all",
            "a/b",
            "a\\b",
            "a..b",
            "nginx; rm -rf /",
            "a b",
            "a$(id)",
            "a`id`",
            "a|b",
            "a&b",
            "a>b",
            "ngínx",
        ] {
            assert!(
                validate_systemd_unit_name(bad).is_err(),
                "deveria rejeitar {:?}",
                bad
            );
        }
        assert!(validate_systemd_unit_name(&"a".repeat(129)).is_err());
        assert!(validate_systemd_unit_name(&"a".repeat(128)).is_ok());
    }

    #[test]
    fn test_t11_validate_safe_mount_path() {
        for ok in ["/", "/var", "/var/log", "/mnt/data-1/a_b.c"] {
            assert_eq!(validate_safe_mount_path(ok).as_deref(), Ok(ok));
        }
        for bad in [
            "",
            " ",
            "var",
            "./var",
            "-h",
            "/var/../etc",
            "/a b",
            "/a;b",
            "/a$HOME",
            "/a\0b",
            "/a\nb",
            "/ação",
            "~/x",
        ] {
            assert!(
                validate_safe_mount_path(bad).is_err(),
                "deveria rejeitar {:?}",
                bad
            );
        }
        assert!(validate_safe_mount_path(&format!("/{}", "a".repeat(256))).is_err());
    }

    #[test]
    fn test_h1_policy_strict_allowlist_for_df_systemctl_and_journalctl() {
        // `df`: posicionais precisam passar em `validate_safe_mount_path` e no máx. 1 caminho
        assert!(denied_reason("df", &["-hT", "/var/../etc"]).contains(".."));
        assert!(denied_reason("df", &["-hT", "relativo"]).contains("absoluto"));
        assert!(denied_reason("df", &["-hT", "/var;id"]).contains("padrão seguro"));
        assert!(denied_reason("df", &["-hT", "/var", "/tmp"]).contains("caminho"));
        assert!(denied_reason("df", &["-hT", "\x0c/var"]).contains("controle"));
        assert!(denied_reason("df", &["-hT", " /var"]).contains("espaços extras"));

        // `systemctl`: bloqueia flags fora da allowlist e whitespace/controles
        for bad in [
            &["status", "--no-pager", "--host=root@10.0.0.1", "nginx"][..],
            &["status", "--no-pager", "--root=/mnt", "nginx"],
            &["status", "--no-pager", "--machine=foo", "nginx"],
            &["status", "--no-pager", "--lines=9999", "nginx"],
            &["status", "--no-pager", "--lines=0", "nginx"],
            &["status", "--no-pager", "--lines=+10", "nginx"],
            &["status", "--no-pager", " restart"],
            &["status", "--no-pager", "nginx;id"],
            &["status", "--no-pager", "nginx", "sshd"],
            &["status", "--no-pager"],
        ] {
            let reason = denied_reason("systemctl", bad);
            assert!(!reason.is_empty(), "deveria negar {:?}", bad);
        }

        // `journalctl`: bloqueia flags não permitidas, sinais '+' e posicionais soltos; aceita apenas allowlist
        for bad in [
            &["--no-pager", "-n", "+10"][..],
            &["--no-pager", "-n", "10", "-u", " nginx\t"],
            &["--no-pager", "-n", "10", "--file=/var/log/syslog"],
            &["--no-pager", "-n", "10", "-D", "/var/log/journal"],
            &["--no-pager", "-n", "10", "--sync"],
            &["--no-pager", "-n", "10", "--update-catalog"],
            &["--no-pager", "-n", "10", "--setup-keys"],
            &["--no-pager", "-n", "10", "--relinquish-var"],
            &["--no-pager", "-n", "10", "-u", "nginx;rm"],
            &["--no-pager", "-n", "10", "-u"],
            &["--no-pager", "-n", "10", "-p", "invalido"],
            &["--no-pager", "-n", "10", "-p"],
            &["--no-pager", "-n", "10", "/bin/sh"],
        ] {
            let reason = denied_reason("journalctl", bad);
            assert!(!reason.is_empty(), "deveria negar {:?}", bad);
        }

        // Formas estritamente permitidas continuam passando
        assert_allowed("df", &["-hT", "/var/log"]);
        assert_allowed(
            "systemctl",
            &["status", "--no-pager", "--lines=25", "nginx.service"],
        );
        assert_allowed(
            "journalctl",
            &["--no-pager", "-n", "50", "-u", "nginx", "-p", "err"],
        );
        assert_allowed(
            "journalctl",
            &[
                "--no-pager",
                "--lines=20",
                "--unit=sshd",
                "--priority=warning",
            ],
        );
    }
}
