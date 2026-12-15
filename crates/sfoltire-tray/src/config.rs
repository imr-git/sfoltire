//! Pure `.env` parsing for the gateway bind address.

use std::path::Path;

/// Host/port the tray probes and opens in the browser.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BindAddr {
    pub host: String,
    pub port: u16,
}

impl Default for BindAddr {
    fn default() -> Self {
        Self {
            host: "127.0.0.1".to_string(),
            port: 8083,
        }
    }
}

impl BindAddr {
    /// Wildcard binds must be probed through loopback.
    pub fn probe_host(&self) -> &str {
        match self.host.as_str() {
            "" | "0.0.0.0" | "::" | "[::]" => "127.0.0.1",
            host => host,
        }
    }

    pub fn web_url(&self) -> String {
        format!("http://127.0.0.1:{}", self.port)
    }

    /// Accepts `127.0.0.1:8083`, `0.0.0.0:8083`, `[::1]:8083`, quoted values.
    pub fn parse(raw: &str) -> Option<Self> {
        let value = raw
            .trim()
            .trim_matches('"')
            .trim_matches('\'')
            .trim()
            .trim_start_matches("http://")
            .trim_start_matches("https://")
            .trim_end_matches('/');
        let (host, port) = value.rsplit_once(':')?;
        let port = port.parse::<u16>().ok()?;
        let host = host
            .trim_start_matches('[')
            .trim_end_matches(']')
            .trim()
            .to_string();
        if host.is_empty() {
            return None;
        }
        Some(Self { host, port })
    }
}

/// Parse `SFOLTIRE_BIND` from `.env` text, falling back to `127.0.0.1:8083`.
pub fn parse_bind_from_env_text(text: &str) -> BindAddr {
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let Some((key, value)) = line.split_once('=') else {
            continue;
        };
        if key.trim() == "SFOLTIRE_BIND" {
            if let Some(bind) = BindAddr::parse(value) {
                return bind;
            }
        }
    }
    BindAddr::default()
}

/// Read `.env` next to the executable; missing/unreadable files use defaults.
pub fn load_bind_from_file(path: &Path) -> BindAddr {
    std::fs::read_to_string(path)
        .map(|text| parse_bind_from_env_text(&text))
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_bind_uses_loopback_8083() {
        assert_eq!(parse_bind_from_env_text(""), BindAddr::default());
        assert_eq!(
            parse_bind_from_env_text("SFOLTIRE_PROJECT=x\n# SFOLTIRE_BIND=9.9.9.9:1\n"),
            BindAddr::default()
        );
    }

    #[test]
    fn parses_wildcard_and_quoted_values() {
        let bind = parse_bind_from_env_text("SFOLTIRE_BIND=0.0.0.0:9000\n");
        assert_eq!(bind.host, "0.0.0.0");
        assert_eq!(bind.port, 9000);
        assert_eq!(bind.probe_host(), "127.0.0.1");
        assert_eq!(bind.web_url(), "http://127.0.0.1:9000");

        let quoted = parse_bind_from_env_text("SFOLTIRE_BIND=\"127.0.0.1:8084\"\n");
        assert_eq!(quoted.port, 8084);
    }

    #[test]
    fn parses_ipv6_hosts_without_brackets() {
        let bind = BindAddr::parse("[::1]:8083").unwrap();
        assert_eq!(bind.host, "::1");
        assert_eq!(bind.probe_host(), "::1");
        assert_eq!(BindAddr::parse("::1:8083").unwrap().host, "::1");
    }

    #[test]
    fn malformed_values_fall_back() {
        assert_eq!(
            parse_bind_from_env_text("SFOLTIRE_BIND=nonsense\n"),
            BindAddr::default()
        );
        assert_eq!(
            parse_bind_from_env_text("SFOLTIRE_BIND=127.0.0.1:99999\n"),
            BindAddr::default()
        );
    }

    #[test]
    fn loads_bind_from_a_dotenv_file() {
        let dir = std::env::temp_dir().join(format!("sfoltire-tray-bind-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join(".env");
        std::fs::write(&path, "SFOLTIRE_PROJECT=x\nSFOLTIRE_BIND=127.0.0.1:9123\n").unwrap();

        let bind = load_bind_from_file(&path);
        assert_eq!(bind.host, "127.0.0.1");
        assert_eq!(bind.port, 9123);
        assert_eq!(
            load_bind_from_file(&dir.join("missing.env")),
            BindAddr::default()
        );

        std::fs::remove_dir_all(&dir).unwrap();
    }
}
