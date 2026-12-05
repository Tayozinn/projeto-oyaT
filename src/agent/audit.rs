use crate::agent::sanitize::{sanitize_and_truncate_tool_output, MAX_AUDIT_OUTPUT_PREVIEW_CHARS};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

pub const DEFAULT_AUDIT_LOG_FILENAME: &str = "servermind_audit.jsonl";

/// Estágios registrados no log de auditoria somente-acréscimo (`C8`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AuditStage {
    Proposed,
    Approved,
    Denied,
    Executed,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AuditEntry {
    pub timestamp_unix_ms: u128,
    pub step: usize,
    pub stage: AuditStage,
    pub tool_name: String,
    pub arguments_json: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub command_line: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub exit_code: Option<i32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub timed_out: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub duration_ms: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub detail_or_output_preview: Option<String>,
    pub output_truncated: bool,
}

/// Gravador de auditoria somente-acréscimo (`OpenOptions::append(true)`, sem truncar histórico — `C8`).
#[derive(Debug, Clone)]
pub struct AuditLogger {
    path: PathBuf,
}

impl AuditLogger {
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self { path: path.into() }
    }

    pub fn from_config_dir(base_dir: &Path) -> Self {
        Self::new(base_dir.join(DEFAULT_AUDIT_LOG_FILENAME))
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    fn now_ms() -> u128 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis()
    }

    pub fn append(&self, entry: &AuditEntry) -> Result<(), String> {
        if let Some(parent) = self.path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).map_err(|e| {
                    format!(
                        "Falha ao preparar diretório do log de auditoria '{}': {}",
                        parent.display(),
                        e
                    )
                })?;
            }
        }
        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)
            .map_err(|e| {
                format!(
                    "Falha ao abrir log de auditoria append-only '{}': {}",
                    self.path.display(),
                    e
                )
            })?;
        let serialized = serde_json::to_string(entry)
            .map_err(|e| format!("Falha ao serializar evento de auditoria: {}", e))?;
        writeln!(file, "{}", serialized).map_err(|e| {
            format!(
                "Falha ao gravar linha no log de auditoria '{}': {}",
                self.path.display(),
                e
            )
        })?;
        file.flush().map_err(|e| {
            format!(
                "Falha ao sincronizar log de auditoria '{}': {}",
                self.path.display(),
                e
            )
        })
    }

    pub fn log_proposed(
        &self,
        step: usize,
        tool_name: &str,
        args: &serde_json::Value,
    ) -> Result<(), String> {
        let (safe_args, truncated) =
            sanitize_and_truncate_tool_output(&args.to_string(), MAX_AUDIT_OUTPUT_PREVIEW_CHARS);
        self.append(&AuditEntry {
            timestamp_unix_ms: Self::now_ms(),
            step,
            stage: AuditStage::Proposed,
            tool_name: tool_name.to_string(),
            arguments_json: safe_args,
            command_line: None,
            exit_code: None,
            timed_out: None,
            duration_ms: None,
            detail_or_output_preview: None,
            output_truncated: truncated,
        })
    }

    pub fn log_approved(
        &self,
        step: usize,
        tool_name: &str,
        args: &serde_json::Value,
        command_line: &str,
    ) -> Result<(), String> {
        let (safe_args, truncated) =
            sanitize_and_truncate_tool_output(&args.to_string(), MAX_AUDIT_OUTPUT_PREVIEW_CHARS);
        self.append(&AuditEntry {
            timestamp_unix_ms: Self::now_ms(),
            step,
            stage: AuditStage::Approved,
            tool_name: tool_name.to_string(),
            arguments_json: safe_args,
            command_line: Some(command_line.to_string()),
            exit_code: None,
            timed_out: None,
            duration_ms: None,
            detail_or_output_preview: Some("policy_readonly_allowlist".to_string()),
            output_truncated: truncated,
        })
    }

    pub fn log_denied(
        &self,
        step: usize,
        tool_name: &str,
        args: &serde_json::Value,
        reason: &str,
    ) -> Result<(), String> {
        let (safe_args, _) =
            sanitize_and_truncate_tool_output(&args.to_string(), MAX_AUDIT_OUTPUT_PREVIEW_CHARS);
        let (safe_reason, truncated) =
            sanitize_and_truncate_tool_output(reason, MAX_AUDIT_OUTPUT_PREVIEW_CHARS);
        self.append(&AuditEntry {
            timestamp_unix_ms: Self::now_ms(),
            step,
            stage: AuditStage::Denied,
            tool_name: tool_name.to_string(),
            arguments_json: safe_args,
            command_line: None,
            exit_code: None,
            timed_out: None,
            duration_ms: None,
            detail_or_output_preview: Some(safe_reason),
            output_truncated: truncated,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn log_executed(
        &self,
        step: usize,
        tool_name: &str,
        args: &serde_json::Value,
        command_line: &str,
        exit_code: Option<i32>,
        timed_out: bool,
        duration_ms: u64,
        raw_output: &str,
    ) -> Result<(), String> {
        let (safe_args, _) =
            sanitize_and_truncate_tool_output(&args.to_string(), MAX_AUDIT_OUTPUT_PREVIEW_CHARS);
        let (preview, truncated) =
            sanitize_and_truncate_tool_output(raw_output, MAX_AUDIT_OUTPUT_PREVIEW_CHARS);
        self.append(&AuditEntry {
            timestamp_unix_ms: Self::now_ms(),
            step,
            stage: AuditStage::Executed,
            tool_name: tool_name.to_string(),
            arguments_json: safe_args,
            command_line: Some(command_line.to_string()),
            exit_code,
            timed_out: Some(timed_out),
            duration_ms: Some(duration_ms),
            detail_or_output_preview: Some(preview),
            output_truncated: truncated,
        })
    }

    pub fn read_recent(&self, limit: usize) -> Result<Vec<AuditEntry>, String> {
        if !self.path.is_file() {
            return Ok(Vec::new());
        }
        let file = File::open(&self.path).map_err(|e| {
            format!(
                "Falha ao ler log de auditoria '{}': {}",
                self.path.display(),
                e
            )
        })?;
        const MAX_INITIAL_DEQUE_CAPACITY: usize = 1024;
        let keep = limit.max(1);
        let mut recent: VecDeque<AuditEntry> =
            VecDeque::with_capacity(keep.min(MAX_INITIAL_DEQUE_CAPACITY));
        let mut reader = BufReader::new(file);
        let mut line_buf: Vec<u8> = Vec::new();
        loop {
            line_buf.clear();
            let bytes = reader.read_until(b'\n', &mut line_buf).map_err(|e| {
                format!(
                    "Falha ao ler log de auditoria '{}': {}",
                    self.path.display(),
                    e
                )
            })?;
            if bytes == 0 {
                break;
            }
            let Ok(line) = std::str::from_utf8(&line_buf) else {
                // Ignora linha com UTF-8 corrompido (ex.: queda de energia mid-write) sem derrubar a leitura.
                continue;
            };
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Ok(entry) = serde_json::from_str::<AuditEntry>(trimmed) {
                if recent.len() == keep {
                    recent.pop_front();
                }
                recent.push_back(entry);
            }
        }
        Ok(recent.into_iter().collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::TempDirGuard;
    use serde_json::json;

    fn logger(temp: &TempDirGuard) -> AuditLogger {
        AuditLogger::from_config_dir(&temp.path)
    }

    #[test]
    fn test_t11_audit_records_full_lifecycle_in_order() {
        let temp = TempDirGuard::new("audit_lifecycle");
        let log = logger(&temp);
        let args = json!({"unit": "nginx"});
        log.log_proposed(1, "systemctl_status", &args).unwrap();
        log.log_approved(
            1,
            "systemctl_status",
            &args,
            "systemctl status --no-pager nginx",
        )
        .unwrap();
        log.log_executed(
            1,
            "systemctl_status",
            &args,
            "systemctl status --no-pager nginx",
            Some(0),
            false,
            12,
            "active (running)",
        )
        .unwrap();
        log.log_denied(2, "rm", &json!({}), "ferramenta desconhecida")
            .unwrap();

        let entries = log.read_recent(10).unwrap();
        let stages: Vec<AuditStage> = entries.iter().map(|e| e.stage).collect();
        assert_eq!(
            stages,
            vec![
                AuditStage::Proposed,
                AuditStage::Approved,
                AuditStage::Executed,
                AuditStage::Denied
            ]
        );
        assert_eq!(entries[2].exit_code, Some(0));
        assert_eq!(entries[2].timed_out, Some(false));
        assert_eq!(entries[2].duration_ms, Some(12));
        assert_eq!(
            entries[3].detail_or_output_preview.as_deref(),
            Some("ferramenta desconhecida")
        );
        assert!(entries[3].command_line.is_none());
        assert!(entries.iter().all(|e| e.timestamp_unix_ms > 0));
    }

    #[test]
    fn test_t11_audit_is_append_only_across_logger_instances() {
        let temp = TempDirGuard::new("audit_append_only");
        logger(&temp).log_proposed(1, "df", &json!({})).unwrap();
        let first = std::fs::read_to_string(logger(&temp).path()).unwrap();
        // Nova instância (ex.: nova sessão) não pode truncar o histórico.
        logger(&temp).log_proposed(1, "free", &json!({})).unwrap();
        let second = std::fs::read_to_string(logger(&temp).path()).unwrap();
        assert!(second.starts_with(&first));
        assert_eq!(second.lines().count(), 2);
    }

    #[test]
    fn test_t11_audit_redacts_secrets_and_truncates_preview() {
        let temp = TempDirGuard::new("audit_redact");
        let log = logger(&temp);
        let token = format!("ghp_{}", "a1B2c3D4e5F6g7H8i9J0");
        let big = format!(
            "{} {}",
            token,
            "y".repeat(MAX_AUDIT_OUTPUT_PREVIEW_CHARS * 2)
        );
        log.log_executed(
            1,
            "journalctl",
            &json!({"unit": token}),
            "journalctl",
            Some(0),
            false,
            1,
            &big,
        )
        .unwrap();
        let raw = std::fs::read_to_string(log.path()).unwrap();
        assert!(!raw.contains(&token), "segredo vazou no log: {}", raw);
        let e = &log.read_recent(1).unwrap()[0];
        assert!(e.output_truncated);
        assert!(e
            .detail_or_output_preview
            .as_ref()
            .unwrap()
            .contains("TRUNCADA"));
    }

    #[test]
    fn test_t11_audit_read_recent_limit_missing_file_and_corrupt_lines() {
        let temp = TempDirGuard::new("audit_read");
        let log = logger(&temp);
        assert!(log.read_recent(5).unwrap().is_empty());
        for step in 1..=5 {
            log.log_proposed(step, "df", &json!({})).unwrap();
        }
        // Linha corrompida e linha em branco são ignoradas sem derrubar a leitura.
        std::fs::OpenOptions::new()
            .append(true)
            .open(log.path())
            .and_then(|mut f| {
                use std::io::Write;
                writeln!(f, "isto não é json")?;
                writeln!(f)
            })
            .unwrap();
        let last2 = log.read_recent(2).unwrap();
        assert_eq!(last2.iter().map(|e| e.step).collect::<Vec<_>>(), vec![4, 5]);
        assert_eq!(log.read_recent(100).unwrap().len(), 5);
        // `limit = 0` devolve ao menos 1 entrada (comportamento atual).
        assert_eq!(log.read_recent(0).unwrap().len(), 1);
    }

    #[test]
    fn test_t11_audit_append_creates_missing_parent_dir_or_reports_error() {
        let temp = TempDirGuard::new("audit_parent");
        let nested = AuditLogger::new(temp.path.join("novo").join("sub").join("a.jsonl"));
        match nested.log_proposed(1, "df", &json!({})) {
            Ok(()) => assert_eq!(nested.read_recent(1).unwrap().len(), 1),
            Err(e) => assert!(e.contains("auditoria"), "erro sem contexto: {}", e),
        }
    }

    #[test]
    fn test_m4_audit_read_recent_streams_large_log_with_bounded_window() {
        let temp = TempDirGuard::new("audit_stream_window");
        let log = logger(&temp);
        for step in 1..=250 {
            log.log_proposed(step, "df", &json!({ "inodes": false }))
                .unwrap();
        }
        // Injeta bytes UTF-8 inválidos no meio do log: deve ser ignorado sem falhar a leitura
        std::fs::OpenOptions::new()
            .append(true)
            .open(log.path())
            .and_then(|mut f| f.write_all(b"\xff\xfe linha invalida\n"))
            .unwrap();
        log.log_proposed(251, "df", &json!({ "inodes": false }))
            .unwrap();

        let last5 = log.read_recent(5).unwrap();
        let steps: Vec<usize> = last5.iter().map(|e| e.step).collect();
        assert_eq!(steps, vec![247, 248, 249, 250, 251]);

        // Limite extremo (`usize::MAX`) não pode causar panic/OOM por pré-alocação
        let all = log.read_recent(usize::MAX).unwrap();
        assert_eq!(all.len(), 251);
    }
}
