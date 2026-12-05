use crate::agent::policy::{validate_safe_mount_path, validate_systemd_unit_name};
use crate::agent::runner::ValidatedCommand;
use crate::chat::backend::ToolSpec;
use serde_json::{json, Value};

/// Limite máximo de linhas permitido em `journalctl` (`C6`/`C7`).
pub const MAX_JOURNALCTL_LINES: u32 = 200;
pub const DEFAULT_JOURNALCTL_LINES: u32 = 50;

/// Trait única de ferramentas do agente (`C6` — Fase 5).
///
/// Uma `Tool` na Fase 5 nunca executa comandos por conta própria: ela declara seu [`ToolSpec`]
/// e traduz o JSON recebido do modelo em um [`ValidatedCommand`] determinístico que ainda passa
/// obrigatoriamente por [`crate::agent::policy::verify_command_against_policy`] antes do [`crate::agent::runner::CommandRunner`].
pub trait Tool: Send + Sync {
    fn name(&self) -> &'static str;
    fn spec(&self) -> ToolSpec;
    fn build_validated_command(&self, arguments: &Value) -> Result<ValidatedCommand, String>;
}

fn reject_unknown_keys(args: &Value, allowed: &[&str], tool_name: &str) -> Result<(), String> {
    if args.is_null() {
        return Ok(());
    }
    let Some(obj) = args.as_object() else {
        return Err(format!(
            "Argumentos de '{}' devem ser um objeto JSON (recebido: {}).",
            tool_name, args
        ));
    };
    for key in obj.keys() {
        if !allowed.contains(&key.as_str()) {
            return Err(format!(
                "Parâmetro desconhecido '{}' para a ferramenta '{}' (permitidos: {:?}).",
                key, tool_name, allowed
            ));
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// 1. `df` — Uso de disco e inodes
// ---------------------------------------------------------------------------

fn parse_optional_bool(
    arguments: &Value,
    key: &str,
    default: bool,
    tool_name: &str,
) -> Result<bool, String> {
    match arguments.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(Value::Bool(b)) => Ok(*b),
        Some(_) => Err(format!(
            "O parâmetro '{}' em '{}' deve ser booleano (true/false).",
            key, tool_name
        )),
    }
}

pub struct DfTool;

impl Tool for DfTool {
    fn name(&self) -> &'static str {
        "df"
    }

    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "df".to_string(),
            description: "Consulta uso de espaço em disco ou inodes em sistemas de arquivos montados (somente leitura via `df`).".to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "inodes": {
                        "type": "boolean",
                        "description": "Se true, inspeciona esgotamento de inodes (`df -i`) em vez de blocos (`df -hT`)."
                    },
                    "path": {
                        "type": "string",
                        "description": "Caminho absoluto opcional a inspecionar (ex.: '/', '/var')."
                    }
                },
                "additionalProperties": false
            }),
        }
    }

    fn build_validated_command(&self, arguments: &Value) -> Result<ValidatedCommand, String> {
        reject_unknown_keys(arguments, &["inodes", "path"], self.name())?;
        let inodes = parse_optional_bool(arguments, "inodes", false, self.name())?;
        let mut args = if inodes {
            vec!["-i".to_string()]
        } else {
            vec!["-hT".to_string()]
        };
        if let Some(raw_path) = arguments.get("path").filter(|v| !v.is_null()) {
            let path_str = raw_path
                .as_str()
                .ok_or_else(|| "O campo 'path' em 'df' deve ser string.".to_string())?;
            args.push(validate_safe_mount_path(path_str)?);
        }
        Ok(ValidatedCommand {
            program: "df".to_string(),
            args,
        })
    }
}

// ---------------------------------------------------------------------------
// 2. `free` — Memória RAM e Swap
// ---------------------------------------------------------------------------

pub struct FreeTool;

impl Tool for FreeTool {
    fn name(&self) -> &'static str {
        "free"
    }

    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "free".to_string(),
            description:
                "Consulta uso atual de memória RAM, buffers/cache e swap (somente leitura via `free -h`)."
                    .to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {},
                "additionalProperties": false
            }),
        }
    }

    fn build_validated_command(&self, arguments: &Value) -> Result<ValidatedCommand, String> {
        reject_unknown_keys(arguments, &[], self.name())?;
        Ok(ValidatedCommand {
            program: "free".to_string(),
            args: vec!["-h".to_string()],
        })
    }
}

// ---------------------------------------------------------------------------
// 3. `uptime` — Tempo ativo e Load Average
// ---------------------------------------------------------------------------

pub struct UptimeTool;

impl Tool for UptimeTool {
    fn name(&self) -> &'static str {
        "uptime"
    }

    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "uptime".to_string(),
            description:
                "Exibe há quanto tempo o servidor está ligado e o load average de 1, 5 e 15 minutos (`uptime`)."
                    .to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {},
                "additionalProperties": false
            }),
        }
    }

    fn build_validated_command(&self, arguments: &Value) -> Result<ValidatedCommand, String> {
        reject_unknown_keys(arguments, &[], self.name())?;
        Ok(ValidatedCommand {
            program: "uptime".to_string(),
            args: Vec::new(),
        })
    }
}

// ---------------------------------------------------------------------------
// 4. `ss` — Sockets e portas TCP/UDP em escuta
// ---------------------------------------------------------------------------

pub struct SsTool;

impl Tool for SsTool {
    fn name(&self) -> &'static str {
        "ss"
    }

    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "ss".to_string(),
            description:
                "Lista portas TCP/UDP em escuta ou resumo de sockets (`ss -tuln` / `ss -s`, somente leitura)."
                    .to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "summary": {
                        "type": "boolean",
                        "description": "Se true, retorna apenas estatísticas agregadas (`ss -s`); padrão false (`ss -tuln`)."
                    }
                },
                "additionalProperties": false
            }),
        }
    }

    fn build_validated_command(&self, arguments: &Value) -> Result<ValidatedCommand, String> {
        reject_unknown_keys(arguments, &["summary"], self.name())?;
        let summary = parse_optional_bool(arguments, "summary", false, self.name())?;
        let flag = if summary { "-s" } else { "-tuln" };
        Ok(ValidatedCommand {
            program: "ss".to_string(),
            args: vec![flag.to_string()],
        })
    }
}

// ---------------------------------------------------------------------------
// 5. `systemctl_status` — Estado de unidade systemd
// ---------------------------------------------------------------------------

pub struct SystemctlStatusTool;

impl Tool for SystemctlStatusTool {
    fn name(&self) -> &'static str {
        "systemctl_status"
    }

    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "systemctl_status".to_string(),
            description:
                "Consulta o estado somente-leitura de uma unidade systemd (`systemctl status --no-pager <unit>`)."
                    .to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "unit": {
                        "type": "string",
                        "description": "Nome da unidade systemd (ex.: 'nginx.service', 'docker', 'ssh')."
                    }
                },
                "required": ["unit"],
                "additionalProperties": false
            }),
        }
    }

    fn build_validated_command(&self, arguments: &Value) -> Result<ValidatedCommand, String> {
        reject_unknown_keys(arguments, &["unit"], self.name())?;
        let raw_unit = arguments
            .get("unit")
            .and_then(|v| v.as_str())
            .ok_or_else(|| {
                "Parâmetro obrigatório 'unit' ausente ou inválido em 'systemctl_status'."
                    .to_string()
            })?;
        let unit = validate_systemd_unit_name(raw_unit)?;
        Ok(ValidatedCommand {
            program: "systemctl".to_string(),
            args: vec![
                "status".to_string(),
                "--no-pager".to_string(),
                "--lines=25".to_string(),
                unit,
            ],
        })
    }
}

// ---------------------------------------------------------------------------
// 6. `journalctl` — Logs recentes limitados do systemd journal
// ---------------------------------------------------------------------------

pub struct JournalctlTool;

impl Tool for JournalctlTool {
    fn name(&self) -> &'static str {
        "journalctl"
    }

    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "journalctl".to_string(),
            description:
                "Lê as últimas linhas do systemd journal sem paginação nem follow (`journalctl --no-pager -n <lines>`)."
                    .to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "unit": {
                        "type": "string",
                        "description": "Unidade opcional para filtrar (`-u <unit>`, ex.: 'nginx.service')."
                    },
                    "lines": {
                        "type": "integer",
                        "description": "Quantidade de linhas recentes (1..=200; padrão 50)."
                    },
                    "errors_only": {
                        "type": "boolean",
                        "description": "Se true, filtra prioridades err..emerg (`-p err`)."
                    }
                },
                "additionalProperties": false
            }),
        }
    }

    fn build_validated_command(&self, arguments: &Value) -> Result<ValidatedCommand, String> {
        reject_unknown_keys(arguments, &["unit", "lines", "errors_only"], self.name())?;
        let lines = match arguments.get("lines").filter(|v| !v.is_null()) {
            Some(v) => {
                let n = v.as_u64().ok_or_else(|| {
                    "O parâmetro 'lines' em 'journalctl' deve ser inteiro entre 1 e 200."
                        .to_string()
                })?;
                if n == 0 || n > MAX_JOURNALCTL_LINES as u64 {
                    return Err(format!(
                        "'lines' em 'journalctl' deve estar entre 1 e {} (recebido: {}).",
                        MAX_JOURNALCTL_LINES, n
                    ));
                }
                n as u32
            }
            None => DEFAULT_JOURNALCTL_LINES,
        };

        let mut args = vec![
            "--no-pager".to_string(),
            "-n".to_string(),
            lines.to_string(),
        ];

        if let Some(raw_unit) = arguments.get("unit").filter(|v| !v.is_null()) {
            let unit_str = raw_unit
                .as_str()
                .ok_or_else(|| "O parâmetro 'unit' em 'journalctl' deve ser string.".to_string())?;
            let unit = validate_systemd_unit_name(unit_str)?;
            args.push("-u".to_string());
            args.push(unit);
        }

        if parse_optional_bool(arguments, "errors_only", false, self.name())? {
            args.push("-p".to_string());
            args.push("err".to_string());
        }

        Ok(ValidatedCommand {
            program: "journalctl".to_string(),
            args,
        })
    }
}

// ---------------------------------------------------------------------------
// 7. `docker_ps` — Containers Docker em execução / parados
// ---------------------------------------------------------------------------

pub struct DockerPsTool;

impl Tool for DockerPsTool {
    fn name(&self) -> &'static str {
        "docker_ps"
    }

    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "docker_ps".to_string(),
            description:
                "Lista containers Docker ativos ou parados (`docker ps`, somente leitura)."
                    .to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "all": {
                        "type": "boolean",
                        "default": true,
                        "description": "Inclui containers parados/exited (`docker ps -a`); padrão: true. Informe false para listar apenas ativos."
                    }
                },
                "additionalProperties": false
            }),
        }
    }

    fn build_validated_command(&self, arguments: &Value) -> Result<ValidatedCommand, String> {
        reject_unknown_keys(arguments, &["all"], self.name())?;
        let mut args = vec!["ps".to_string()];
        if parse_optional_bool(arguments, "all", true, self.name())? {
            args.push("-a".to_string());
        }
        Ok(ValidatedCommand {
            program: "docker".to_string(),
            args,
        })
    }
}

/// Registro imutável das 7 ferramentas somente-leitura da Fase 5 (`C6`).
pub struct ReadonlyToolRegistry {
    tools: Vec<Box<dyn Tool>>,
}

impl Default for ReadonlyToolRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl ReadonlyToolRegistry {
    pub fn new() -> Self {
        Self {
            tools: vec![
                Box::new(DfTool),
                Box::new(FreeTool),
                Box::new(UptimeTool),
                Box::new(SsTool),
                Box::new(SystemctlStatusTool),
                Box::new(JournalctlTool),
                Box::new(DockerPsTool),
            ],
        }
    }

    pub fn specs(&self) -> Vec<ToolSpec> {
        self.tools.iter().map(|t| t.spec()).collect()
    }

    pub fn find(&self, raw_name: &str) -> Option<&dyn Tool> {
        let normalized = match raw_name.trim() {
            "systemctl" | "systemctl status" => "systemctl_status",
            "docker" | "docker ps" => "docker_ps",
            other => other,
        };
        self.tools
            .iter()
            .find(|t| t.name() == normalized)
            .map(|b| b.as_ref())
    }

    pub fn tool_names(&self) -> Vec<&'static str> {
        self.tools.iter().map(|t| t.name()).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agent::policy::{verify_command_against_policy, PolicyDecision};

    fn build(tool: &str, args: Value) -> Result<ValidatedCommand, String> {
        ReadonlyToolRegistry::new()
            .find(tool)
            .unwrap_or_else(|| panic!("ferramenta {} ausente", tool))
            .build_validated_command(&args)
    }

    fn line(tool: &str, args: Value) -> String {
        build(tool, args).unwrap().display_command_line()
    }

    #[test]
    fn test_t11_tools_build_expected_commands() {
        assert_eq!(line("df", json!({})), "df -hT");
        assert_eq!(line("df", Value::Null), "df -hT");
        assert_eq!(line("df", json!({"inodes": true})), "df -i");
        assert_eq!(line("df", json!({"path": "/var"})), "df -hT /var");
        assert_eq!(line("free", json!({})), "free -h");
        assert_eq!(line("uptime", json!({})), "uptime");
        assert_eq!(line("ss", json!({})), "ss -tuln");
        assert_eq!(line("ss", json!({"summary": true})), "ss -s");
        assert_eq!(
            line("systemctl_status", json!({"unit": "nginx"})),
            "systemctl status --no-pager --lines=25 nginx"
        );
        assert_eq!(
            line(
                "journalctl",
                json!({"unit": "nginx", "lines": 20, "errors_only": true})
            ),
            "journalctl --no-pager -n 20 -u nginx -p err"
        );
        assert_eq!(line("journalctl", json!({})), "journalctl --no-pager -n 50");
        assert_eq!(line("docker_ps", json!({})), "docker ps -a");
        assert_eq!(line("docker_ps", json!({"all": false})), "docker ps");
    }

    #[test]
    fn test_t11_tools_reject_unknown_keys_and_non_objects() {
        for tool in ["df", "free", "uptime", "ss", "journalctl", "docker_ps"] {
            let err = build(tool, json!({"follow": true})).unwrap_err();
            assert!(err.contains("desconhecido"), "{}: {}", tool, err);
        }
        let err = build(
            "systemctl_status",
            json!({"unit": "nginx", "action": "restart"}),
        )
        .unwrap_err();
        assert!(err.contains("desconhecido"));
        let err = build("df", json!("-h")).unwrap_err();
        assert!(err.contains("objeto JSON"), "{}", err);
        assert!(build("df", json!([1, 2])).is_err());
    }

    #[test]
    fn test_t11_tools_validate_inputs() {
        assert!(build("systemctl_status", json!({})).is_err());
        assert!(build("systemctl_status", json!({"unit": 5})).is_err());
        assert!(build("systemctl_status", json!({"unit": "a;b"})).is_err());
        assert!(build("systemctl_status", json!({"unit": "-x"})).is_err());
        assert!(build("df", json!({"path": 3})).is_err());
        assert!(build("df", json!({"path": "relativo"})).is_err());
        assert!(build("df", json!({"path": "/a/../b"})).is_err());
        assert!(build("df", json!({"path": "-h"})).is_err());
        assert!(build("journalctl", json!({"unit": "a b"})).is_err());
        assert!(build("journalctl", json!({"unit": 1})).is_err());
    }

    #[test]
    fn test_t11_journalctl_lines_bounds() {
        assert!(build("journalctl", json!({"lines": 0})).is_err());
        assert!(build("journalctl", json!({"lines": 201})).is_err());
        assert!(build("journalctl", json!({"lines": -1})).is_err());
        assert!(build("journalctl", json!({"lines": "10"})).is_err());
        assert!(build("journalctl", json!({"lines": 1.5})).is_err());
        assert!(line("journalctl", json!({"lines": 1})).contains("-n 1"));
        assert!(line("journalctl", json!({"lines": 200})).contains("-n 200"));
    }

    #[test]
    fn test_t11_every_tool_command_passes_the_policy() {
        let samples = [
            ("df", json!({})),
            ("df", json!({"inodes": true, "path": "/var/log"})),
            ("free", json!({})),
            ("uptime", json!({})),
            ("ss", json!({})),
            ("ss", json!({"summary": true})),
            (
                "systemctl_status",
                json!({"unit": "postgresql@16-main.service"}),
            ),
            (
                "journalctl",
                json!({"unit": "nginx", "lines": 200, "errors_only": true}),
            ),
            ("docker_ps", json!({})),
            ("docker_ps", json!({"all": false})),
        ];
        for (tool, args) in samples {
            let cmd = build(tool, args.clone()).unwrap();
            match verify_command_against_policy(tool, &cmd) {
                Ok(PolicyDecision::Allowed { .. }) => {}
                other => panic!("{} {} negado pela política: {:?}", tool, args, other),
            }
        }
    }

    #[test]
    fn test_t11_registry_names_specs_and_aliases() {
        let reg = ReadonlyToolRegistry::new();
        let names = reg.tool_names();
        assert_eq!(
            names,
            vec![
                "df",
                "free",
                "uptime",
                "ss",
                "systemctl_status",
                "journalctl",
                "docker_ps"
            ]
        );
        let spec_names: Vec<String> = reg.specs().into_iter().map(|s| s.name).collect();
        assert_eq!(spec_names, names);
        for spec in reg.specs() {
            assert_eq!(spec.input_schema["type"], "object");
            assert_eq!(spec.input_schema["additionalProperties"], false);
            assert!(!spec.description.is_empty());
        }
        assert_eq!(reg.find("systemctl").unwrap().name(), "systemctl_status");
        assert_eq!(
            reg.find("systemctl status").unwrap().name(),
            "systemctl_status"
        );
        assert_eq!(reg.find(" docker ps ").unwrap().name(), "docker_ps");
        assert_eq!(reg.find("docker").unwrap().name(), "docker_ps");
        for unknown in ["rm", "sh", "bash", "systemctl_restart", "docker_run", ""] {
            assert!(
                reg.find(unknown).is_none(),
                "{} não deveria existir",
                unknown
            );
        }
    }

    #[test]
    fn test_m2_tools_reject_non_boolean_flag_types_and_document_docker_ps_default() {
        for bad in [json!("yes"), json!("true"), json!(1), json!([]), json!({})] {
            assert!(
                DfTool
                    .build_validated_command(&json!({ "inodes": bad }))
                    .is_err(),
                "df.inodes deveria rejeitar {:?}",
                bad
            );
            assert!(
                SsTool
                    .build_validated_command(&json!({ "summary": bad }))
                    .is_err(),
                "ss.summary deveria rejeitar {:?}",
                bad
            );
            assert!(
                JournalctlTool
                    .build_validated_command(&json!({ "errors_only": bad }))
                    .is_err(),
                "journalctl.errors_only deveria rejeitar {:?}",
                bad
            );
            assert!(
                DockerPsTool
                    .build_validated_command(&json!({ "all": bad }))
                    .is_err(),
                "docker_ps.all deveria rejeitar {:?}",
                bad
            );
        }

        // `null` ou ausente continua usando o padrão de cada ferramenta
        assert_eq!(
            DfTool
                .build_validated_command(&json!({ "inodes": null }))
                .unwrap()
                .args,
            vec!["-hT"]
        );
        assert_eq!(
            DockerPsTool
                .build_validated_command(&json!({ "all": null }))
                .unwrap()
                .args,
            vec!["ps", "-a"]
        );
        let desc = DockerPsTool.spec().input_schema["properties"]["all"]["description"]
            .as_str()
            .unwrap()
            .to_lowercase();
        assert!(
            desc.contains("padrão: true") || desc.contains("padrão true"),
            "descrição de docker_ps.all deve explicitar o padrão true: {}",
            desc
        );
    }
}
