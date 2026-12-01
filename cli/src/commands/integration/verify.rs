//! `nasiko agents verify-usage`: compares the token usage an import would report for each past session
//! with the usage the agent itself recorded for it, offline. Nothing is captured, queued or sent.

use anyhow::{Result, bail};
use serde_json::Value;
use std::collections::HashMap;
use std::ops::AddAssign;
use std::path::Path;

use super::agents::{Agent, codex};
use super::model::{SessionSnapshot, Turn};
use super::report::complete_turns;

/// Tokens by class, cache-exclusive input as the platform prices it.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct Tokens {
    input: u64,
    output: u64,
    cache_read: u64,
    cache_write: u64,
}

impl Tokens {
    fn total(&self) -> u64 {
        self.input + self.output + self.cache_read + self.cache_write
    }
}

impl AddAssign for Tokens {
    fn add_assign(&mut self, other: Self) {
        self.input += other.input;
        self.output += other.output;
        self.cache_read += other.cache_read;
        self.cache_write += other.cache_write;
    }
}

fn calls_usage(turns: &[Turn]) -> Tokens {
    let mut sum = Tokens::default();
    for call in turns.iter().flat_map(|turn| &turn.calls) {
        sum += Tokens {
            input: call.input_tokens,
            output: call.output_tokens,
            cache_read: call.cache_read_tokens,
            cache_write: call.cache_creation_tokens,
        };
    }
    sum
}

/// The usage of every call the parser found, and of those an import would upload: the calls of
/// complete turns.
fn parsed_and_reported(snapshot: &SessionSnapshot) -> (Tokens, Tokens) {
    (
        calls_usage(&snapshot.turns),
        calls_usage(&complete_turns(&snapshot.turns)),
    )
}

/// Codex's own total: the cumulative usage of the rollout's last `token_count` event.
fn codex_own(rollout: &str) -> Option<Tokens> {
    let [input, output, cache_read, cache_write] = codex::rollout_usage(rollout)?;
    Some(Tokens {
        input,
        output,
        cache_read,
        cache_write,
    })
}

/// Claude Code's own total: each API response's usage once. A response's usage is repeated on every
/// content block it wrote, under the same request and message id; the last copy is the final one.
fn claude_own(transcript: &str) -> Option<Tokens> {
    let mut by_response: HashMap<String, Tokens> = HashMap::new();
    for entry in transcript
        .lines()
        .filter_map(|line| serde_json::from_str::<Value>(line).ok())
    {
        let (Some(id), Some(usage)) = (
            entry.pointer("/message/id").and_then(Value::as_str),
            entry.pointer("/message/usage"),
        ) else {
            continue;
        };
        let request = entry["requestId"].as_str().unwrap_or_default();
        let count = |key: &str| usage[key].as_u64().unwrap_or(0);
        by_response.insert(
            format!("{request}\0{id}"),
            Tokens {
                input: count("input_tokens"),
                output: count("output_tokens"),
                cache_read: count("cache_read_input_tokens"),
                cache_write: count("cache_creation_input_tokens"),
            },
        );
    }
    (!by_response.is_empty()).then(|| {
        let mut sum = Tokens::default();
        for tokens in by_response.into_values() {
            sum += tokens;
        }
        sum
    })
}

/// The signed gap of `reported` against `own`, in percent of `own`.
fn gap_percent(own: u64, reported: u64) -> f64 {
    if own == 0 {
        return if reported == 0 { 0.0 } else { f64::INFINITY };
    }
    (reported as f64 - own as f64) * 100.0 / own as f64
}

#[derive(Default)]
struct Tally {
    sessions: usize,
    skipped: usize,
    drifted: usize,
    own: Tokens,
    parsed: Tokens,
    reported: Tokens,
    /// The session whose totals differ by the most tokens: its name, own and reported total.
    worst: Option<(String, u64, u64)>,
}

impl Tally {
    fn add(
        &mut self,
        name: String,
        own: Tokens,
        (parsed, reported): (Tokens, Tokens),
        max_gap: f64,
    ) {
        self.sessions += 1;
        self.own += own;
        self.parsed += parsed;
        self.reported += reported;
        let (own, reported) = (own.total(), reported.total());
        if gap_percent(own, reported).abs() > max_gap {
            self.drifted += 1;
        }
        let worse = self
            .worst
            .as_ref()
            .is_none_or(|(_, o, r)| o.abs_diff(*r) < own.abs_diff(reported));
        if worse {
            self.worst = Some((name, own, reported));
        }
    }
}

fn own_usage(agent: Agent, content: &str) -> Option<Tokens> {
    match agent {
        Agent::Codex => codex_own(content),
        Agent::Claude => claude_own(content),
        Agent::OpenCode | Agent::Cursor => None,
    }
}

/// A session's file name without extension, cut short: enough to find it, none of its path.
fn short_name(key: &str) -> String {
    let stem = Path::new(key)
        .file_stem()
        .map(|stem| stem.to_string_lossy().into_owned())
        .unwrap_or_default();
    stem.chars()
        .rev()
        .take(12)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect()
}

fn human(tokens: u64) -> String {
    match tokens {
        t if t >= 1_000_000_000 => format!("{:.2}B", t as f64 / 1e9),
        t if t >= 1_000_000 => format!("{:.1}M", t as f64 / 1e6),
        t if t >= 1_000 => format!("{:.1}K", t as f64 / 1e3),
        t => t.to_string(),
    }
}

fn verify(agent: Agent, max_gap: f64) -> Result<Tally> {
    let mut tally = Tally::default();
    for session in agent.past_sessions()? {
        let own = std::fs::read_to_string(&session.key)
            .ok()
            .and_then(|content| own_usage(agent, &content));
        let snapshot = agent.past_snapshot(session.source);
        match (own, snapshot) {
            (Some(own), Ok(snapshot)) => tally.add(
                short_name(&session.key),
                own,
                parsed_and_reported(&snapshot),
                max_gap,
            ),
            _ => tally.skipped += 1,
        }
    }
    Ok(tally)
}

/// Prints, per agent, what an import would report against what the agent recorded; fails when an
/// agent's total differs by more than `max_gap` percent.
pub fn verify_usage(agent: Option<Agent>, max_gap: f64) -> Result<()> {
    let agents: Vec<Agent> = match agent {
        Some(agent) if matches!(agent, Agent::Codex | Agent::Claude) => vec![agent],
        Some(agent) => bail!(
            "verify-usage can't read {}'s own usage yet",
            agent.spec().display_name
        ),
        None => vec![Agent::Codex, Agent::Claude],
    };
    let mut over = Vec::new();
    for agent in agents {
        let tally = verify(agent, max_gap)?;
        let gap = gap_percent(tally.own.total(), tally.reported.total());
        println!(
            "{}: {} sessions ({} unreadable or without usage), {} off by more than {max_gap}%",
            agent.spec().display_name,
            tally.sessions,
            tally.skipped,
            tally.drifted
        );
        println!(
            "  {:<12}{:>12}{:>16}{:>10}",
            "class", "agent's own", "nasiko reports", "gap"
        );
        for (class, own, reported) in [
            ("input", tally.own.input, tally.reported.input),
            ("output", tally.own.output, tally.reported.output),
            (
                "cache read",
                tally.own.cache_read,
                tally.reported.cache_read,
            ),
            (
                "cache write",
                tally.own.cache_write,
                tally.reported.cache_write,
            ),
            ("total", tally.own.total(), tally.reported.total()),
        ] {
            println!(
                "  {class:<12}{:>12}{:>16}{:>9.1}%",
                human(own),
                human(reported),
                gap_percent(own, reported)
            );
        }
        let (own, parsed, reported) = (
            tally.own.total(),
            tally.parsed.total(),
            tally.reported.total(),
        );
        println!(
            "  of the difference: {} never parsed into a call, {} held back in turns not complete",
            human(own.saturating_sub(parsed)),
            human(parsed.saturating_sub(reported))
        );
        if parsed > own {
            println!(
                "  parsed calls exceed the agent's own total by {}",
                human(parsed - own)
            );
        }
        if let Some((name, own, reported)) = &tally.worst {
            println!(
                "  worst session …{name}: {} recorded, {} reported",
                human(*own),
                human(*reported)
            );
        }
        if gap.abs() > max_gap {
            over.push(agent.spec().display_name);
        }
    }
    if !over.is_empty() {
        bail!(
            "usage differs by more than {max_gap}% for {}",
            over.join(", ")
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn claude_own_counts_each_response_once() {
        let transcript = r#"{"type":"assistant","requestId":"r1","message":{"id":"m1","usage":{"input_tokens":3,"output_tokens":1,"cache_read_input_tokens":100,"cache_creation_input_tokens":20}}}
{"type":"assistant","requestId":"r1","message":{"id":"m1","usage":{"input_tokens":3,"output_tokens":9,"cache_read_input_tokens":100,"cache_creation_input_tokens":20}}}
{"type":"user","message":{"content":"next"}}
{"type":"assistant","requestId":"r2","message":{"id":"m2","usage":{"input_tokens":5,"output_tokens":2}}}"#;
        assert_eq!(
            claude_own(transcript),
            Some(Tokens {
                input: 8,
                output: 11,
                cache_read: 100,
                cache_write: 20
            })
        );
    }

    #[test]
    fn codex_own_is_the_last_cumulative_count_with_cache_taken_out_of_input() {
        let rollout = r#"{"type":"event_msg","payload":{"type":"token_count","info":{"total_token_usage":{"input_tokens":100,"cached_input_tokens":60,"output_tokens":10}}}}
{"type":"event_msg","payload":{"type":"token_count","info":{"total_token_usage":{"input_tokens":250,"cached_input_tokens":200,"output_tokens":30}}}}"#;
        assert_eq!(
            codex_own(rollout),
            Some(Tokens {
                input: 50,
                output: 30,
                cache_read: 200,
                cache_write: 0
            })
        );
    }

    #[test]
    fn gap_is_signed_against_the_agents_own_total() {
        assert_eq!(gap_percent(200, 150), -25.0);
        assert_eq!(gap_percent(0, 0), 0.0);
        assert!(gap_percent(0, 1).is_infinite());
    }
}
