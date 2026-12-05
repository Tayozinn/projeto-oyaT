//! Tratamento multiplataforma de sinais de interrupção (`Ctrl+C`) sem crates externas.

#[cfg(windows)]
mod ctrlc_imp {
    use std::sync::atomic::{AtomicBool, Ordering};

    type Bool = i32;
    type Dword = u32;
    type HandlerRoutine = unsafe extern "system" fn(Dword) -> Bool;

    const CTRL_C_EVENT: Dword = 0;
    const CTRL_BREAK_EVENT: Dword = 1;
    const TRUE: Bool = 1;
    const FALSE: Bool = 0;

    #[link(name = "kernel32")]
    extern "system" {
        fn SetConsoleCtrlHandler(handler: Option<HandlerRoutine>, add: Bool) -> Bool;
    }

    static GLOBAL_CTRL_C_TRIGGERED: AtomicBool = AtomicBool::new(false);

    unsafe extern "system" fn console_ctrl_handler(ctrl_type: Dword) -> Bool {
        if ctrl_type == CTRL_C_EVENT || ctrl_type == CTRL_BREAK_EVENT {
            GLOBAL_CTRL_C_TRIGGERED.store(true, Ordering::SeqCst);
            TRUE
        } else {
            FALSE
        }
    }

    /// Guarda RAII que registra o handler de `Ctrl+C` no console do Windows e o remove no `Drop`.
    pub struct CtrlCGuard {
        registered: bool,
    }

    impl CtrlCGuard {
        pub fn install() -> Self {
            GLOBAL_CTRL_C_TRIGGERED.store(false, Ordering::SeqCst);
            // SAFETY: `console_ctrl_handler` respeita a assinatura `extern "system" fn(u32) -> i32`
            // da API Win32 e realiza apenas escrita atômica em `GLOBAL_CTRL_C_TRIGGERED`.
            let ok = unsafe { SetConsoleCtrlHandler(Some(console_ctrl_handler), TRUE) != 0 };
            Self { registered: ok }
        }

        pub fn is_triggered(&self) -> bool {
            GLOBAL_CTRL_C_TRIGGERED.load(Ordering::SeqCst)
        }
    }

    impl Drop for CtrlCGuard {
        fn drop(&mut self) {
            if self.registered {
                // SAFETY: desregistra o mesmo handler instalado em `install`.
                unsafe {
                    let _ = SetConsoleCtrlHandler(Some(console_ctrl_handler), FALSE);
                }
            }
        }
    }
}

#[cfg(unix)]
mod ctrlc_imp {
    use std::ffi::{c_int, c_void};
    use std::sync::atomic::{AtomicBool, Ordering};

    const SIGINT: c_int = 2;

    extern "C" {
        fn signal(signum: c_int, handler: *const c_void) -> *const c_void;
    }

    static GLOBAL_CTRL_C_TRIGGERED: AtomicBool = AtomicBool::new(false);

    extern "C" fn unix_sigint_handler(_sig: c_int) {
        GLOBAL_CTRL_C_TRIGGERED.store(true, Ordering::SeqCst);
    }

    /// Guarda RAII que registra o handler de `SIGINT` (`Ctrl+C`) em Linux/Unix
    /// e restaura o handler anterior no `Drop`, sem dependências externas.
    pub struct CtrlCGuard {
        previous_handler: Option<*const c_void>,
    }

    impl CtrlCGuard {
        pub fn install() -> Self {
            GLOBAL_CTRL_C_TRIGGERED.store(false, Ordering::SeqCst);
            let sig_err = std::ptr::without_provenance::<c_void>(usize::MAX);
            // SAFETY: `unix_sigint_handler` respeita a ABI `extern "C" fn(c_int)` esperada
            // por `signal(2)` e executa apenas `AtomicBool::store`, operação lock-free e
            // async-signal-safe segundo POSIX.
            let prev = unsafe { signal(SIGINT, unix_sigint_handler as *const c_void) };
            let previous_handler = if prev == sig_err { None } else { Some(prev) };
            Self { previous_handler }
        }

        pub fn is_triggered(&self) -> bool {
            GLOBAL_CTRL_C_TRIGGERED.load(Ordering::SeqCst)
        }
    }

    impl Drop for CtrlCGuard {
        fn drop(&mut self) {
            if let Some(prev) = self.previous_handler.take() {
                // SAFETY: restaura exatamente o ponteiro de handler retornado por `signal(SIGINT, ...)`.
                unsafe {
                    let _ = signal(SIGINT, prev);
                }
            }
        }
    }
}

#[cfg(all(not(windows), not(unix)))]
mod ctrlc_imp {
    /// Guarda RAII de compatibilidade em plataformas sem Win32 nem POSIX.
    pub struct CtrlCGuard;

    impl CtrlCGuard {
        pub fn install() -> Self {
            Self
        }

        pub fn is_triggered(&self) -> bool {
            false
        }
    }
}

pub use ctrlc_imp::CtrlCGuard;

#[cfg(test)]
mod tests {
    use super::CtrlCGuard;
    use std::sync::Mutex;

    static SIGNAL_TEST_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn test_ctrlc_guard_install_and_drop() {
        let _lock = SIGNAL_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let guard = CtrlCGuard::install();
        assert!(!guard.is_triggered());
        drop(guard);
    }

    #[test]
    fn test_h5_ctrlc_guard_captures_sigint_on_unix() {
        #[cfg(unix)]
        {
            use std::ffi::c_int;
            const SIGINT: c_int = 2;
            extern "C" {
                fn raise(sig: c_int) -> c_int;
            }

            let _lock = SIGNAL_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            let guard = CtrlCGuard::install();
            assert!(!guard.is_triggered());
            // SAFETY: o handler instalado por `CtrlCGuard::install` captura `SIGINT`
            // marcando apenas `GLOBAL_CTRL_C_TRIGGERED` sem encerrar o processo.
            let rc = unsafe { raise(SIGINT) };
            assert_eq!(rc, 0, "raise(SIGINT) deveria retornar 0");
            assert!(
                guard.is_triggered(),
                "CtrlCGuard deveria detectar SIGINT em Linux/Unix"
            );
            drop(guard);

            // Reinstalar deve resetar o estado para `false`
            let guard2 = CtrlCGuard::install();
            assert!(!guard2.is_triggered());
            drop(guard2);
        }
    }
}
