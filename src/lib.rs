use serde::{Deserialize, Serialize};

// ---------------------------------------------------------------------------
// RoomPhase
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RoomPhase {
    Gestating,
    Forming,
    Maturing,
    Stable,
    Dissolving,
}

// ---------------------------------------------------------------------------
// SimpleRoom
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SimpleRoom {
    pub id: usize,
    pub vibe: f64,
    pub confidence: f64,
    pub readings_seen: usize,
    pub predictions_made: usize,
    pub sum_squared_error: f64,
    pub phase: RoomPhase,
}

impl SimpleRoom {
    const LEARNING_RATE: f64 = 0.1;

    pub fn new(id: usize) -> Self {
        Self {
            id,
            vibe: 0.0,
            confidence: 0.0,
            readings_seen: 0,
            predictions_made: 0,
            sum_squared_error: 0.0,
            phase: RoomPhase::Gestating,
        }
    }

    /// Absorb a reading using exponential moving average, return current vibe.
    pub fn process(&mut self, value: f64) -> f64 {
        self.readings_seen += 1;

        if self.readings_seen == 1 {
            self.vibe = value;
            self.confidence = 0.1;
        } else {
            let alpha = Self::LEARNING_RATE.min(1.0 / self.readings_seen as f64);
            self.vibe = self.vibe * (1.0 - alpha) + value * alpha;
            self.confidence = (1.0 - 1.0 / self.readings_seen as f64).min(0.99);
        }

        self.update_phase();
        self.vibe
    }

    /// Return current vibe as a prediction.
    pub fn predict(&self) -> f64 {
        self.vibe
    }

    /// Record a prediction error (call before process with the prediction).
    pub fn record_error(&mut self, actual: f64) {
        let err = self.predict() - actual;
        self.sum_squared_error += err * err;
        self.predictions_made += 1;
    }

    /// RMSE-based accuracy: returns 1.0 - normalised RMSE, clamped to [0, 1].
    pub fn accuracy(&self) -> f64 {
        if self.predictions_made == 0 {
            return 0.0;
        }
        let rmse = (self.sum_squared_error / self.predictions_made as f64).sqrt();
        (1.0 - rmse).clamp(0.0, 1.0)
    }

    fn update_phase(&mut self) {
        self.phase = match self.readings_seen {
            0 => RoomPhase::Gestating,
            1..=2 => RoomPhase::Forming,
            3..=9 => RoomPhase::Maturing,
            _ if self.confidence >= 0.95 => RoomPhase::Stable,
            10.. => RoomPhase::Maturing,
        };
    }
}

// ---------------------------------------------------------------------------
// Venue
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Venue {
    pub rooms: Vec<SimpleRoom>,
    pub name: String,
    pub personality: Vec<f64>,
}

impl Venue {
    pub fn new(name: impl Into<String>, n_rooms: usize) -> Self {
        let rooms = (0..n_rooms).map(SimpleRoom::new).collect();
        Self {
            rooms,
            name: name.into(),
            personality: Vec::new(),
        }
    }

    /// Weighted average of room vibes (weight = confidence).
    /// Falls back to unweighted average if total confidence ≈ 0.
    pub fn venue_vibe(&self) -> f64 {
        if self.rooms.is_empty() {
            return 0.0;
        }
        let total_conf: f64 = self.rooms.iter().map(|r| r.confidence).sum();
        if total_conf < 1e-9 {
            let sum: f64 = self.rooms.iter().map(|r| r.vibe).sum();
            return sum / self.rooms.len() as f64;
        }
        let weighted: f64 = self.rooms.iter().map(|r| r.vibe * r.confidence).sum();
        weighted / total_conf
    }

    pub fn process(&mut self, room_idx: usize, value: f64) {
        if let Some(room) = self.rooms.get_mut(room_idx) {
            room.process(value);
        }
    }

    /// Snapshot current venue_vibe into personality history.
    pub fn snapshot(&mut self) {
        self.personality.push(self.venue_vibe());
    }
}

// ---------------------------------------------------------------------------
// ConservationTracker
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ConservationTracker {
    pub total_input: f64,
    pub total_output: f64,
}

impl ConservationTracker {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn record_input(&mut self, amount: f64) {
        self.total_input += amount;
    }

    pub fn record_output(&mut self, amount: f64) {
        self.total_output += amount;
    }

    /// Absolute difference between input and output.
    pub fn conservation_error(&self) -> f64 {
        (self.total_input - self.total_output).abs()
    }

    pub fn is_conserved(&self, tolerance: f64) -> bool {
        self.conservation_error() <= tolerance
    }
}

// ---------------------------------------------------------------------------
// Experiment types
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Topology {
    Star,
    Ring,
    Mesh,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SignalType {
    Constant,
    Sine,
    RandomWalk,
    Spike,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExperimentConfig {
    pub n_rooms: usize,
    pub n_observations: usize,
    pub topology: Topology,
    pub signal: SignalType,
}

impl Default for ExperimentConfig {
    fn default() -> Self {
        Self {
            n_rooms: 5,
            n_observations: 100,
            topology: Topology::Star,
            signal: SignalType::Sine,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExperimentResult {
    pub conservation_error: f64,
    pub avg_accuracy: f64,
    pub phase_distribution: std::collections::HashMap<RoomPhase, usize>,
    pub venue_personality_len: usize,
}

// ---------------------------------------------------------------------------
// run_experiment
// ---------------------------------------------------------------------------

pub fn run_experiment(config: ExperimentConfig) -> ExperimentResult {
    let mut venue = Venue::new("experiment", config.n_rooms);
    let mut conservation = ConservationTracker::new();
    let mut rng_state: f64 = 42.0;

    for obs in 0..config.n_observations {
        let t = obs as f64;

        // Determine which room(s) get the signal based on topology.
        let target_rooms = match config.topology {
            Topology::Star => vec![0], // hub room
            Topology::Ring => vec![obs % config.n_rooms],
            Topology::Mesh => (0..config.n_rooms).collect(),
        };

        for &room_idx in &target_rooms {
            if room_idx >= config.n_rooms {
                continue;
            }

            let signal_value = match config.signal {
                SignalType::Constant => 1.0,
                SignalType::Sine => (t * 0.1).sin(),
                SignalType::RandomWalk => {
                    // Simple LCG-style random walk.
                    rng_state = (rng_state * 1664525.0 + 1013904223.0) % (1 << 30) as f64;
                    let noise = (rng_state / (1 << 30) as f64) - 0.5;
                    if room_idx < venue.rooms.len() {
                        venue.rooms[room_idx].vibe + noise
                    } else {
                        noise
                    }
                }
                SignalType::Spike => {
                    if obs % 20 == 0 {
                        10.0
                    } else {
                        0.0
                    }
                }
            };

            conservation.record_input(signal_value);
            if let Some(room) = venue.rooms.get_mut(room_idx) {
                let prediction = room.predict();
                let error = (prediction - signal_value).powi(2);
                room.sum_squared_error += error;
                room.predictions_made += 1;
                let output = room.process(signal_value);
                conservation.record_output(output);
            }
        }

        venue.snapshot();
    }

    // Compute results.
    let avg_accuracy = if venue.rooms.is_empty() {
        0.0
    } else {
        let sum: f64 = venue.rooms.iter().map(|r| r.accuracy()).sum();
        sum / venue.rooms.len() as f64
    };

    let mut phase_distribution = std::collections::HashMap::new();
    for room in &venue.rooms {
        *phase_distribution.entry(room.phase).or_insert(0) += 1;
    }

    ExperimentResult {
        conservation_error: conservation.conservation_error(),
        avg_accuracy,
        phase_distribution,
        venue_personality_len: venue.personality.len(),
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    // ---- SimpleRoom tests ----

    #[test]
    fn test_room_new_defaults() {
        let room = SimpleRoom::new(0);
        assert_eq!(room.id, 0);
        assert_eq!(room.vibe, 0.0);
        assert_eq!(room.confidence, 0.0);
        assert_eq!(room.readings_seen, 0);
        assert_eq!(room.phase, RoomPhase::Gestating);
    }

    #[test]
    fn test_room_first_reading() {
        let mut room = SimpleRoom::new(1);
        let v = room.process(5.0);
        assert_eq!(v, 5.0);
        assert_eq!(room.readings_seen, 1);
        assert_eq!(room.phase, RoomPhase::Forming);
    }

    #[test]
    fn test_room_converges() {
        let mut room = SimpleRoom::new(0);
        for _ in 0..100 {
            room.process(10.0);
        }
        assert!((room.vibe - 10.0).abs() < 0.5);
        assert!(room.confidence > 0.9);
    }

    #[test]
    fn test_room_phase_progression() {
        let mut room = SimpleRoom::new(0);
        assert_eq!(room.phase, RoomPhase::Gestating);
        room.process(1.0);
        assert_eq!(room.phase, RoomPhase::Forming);
        room.process(1.0);
        room.process(1.0);
        assert_eq!(room.phase, RoomPhase::Maturing);
    }

    #[test]
    fn test_room_predict() {
        let mut room = SimpleRoom::new(0);
        room.process(3.0);
        assert_eq!(room.predict(), room.vibe);
    }

    #[test]
    fn test_room_accuracy_no_predictions() {
        let room = SimpleRoom::new(0);
        assert_eq!(room.accuracy(), 0.0);
    }

    #[test]
    fn test_room_accuracy_perfect() {
        let mut room = SimpleRoom::new(0);
        room.process(5.0);
        // Record error where prediction matches actual.
        room.sum_squared_error = 0.0;
        room.predictions_made = 10;
        assert!((room.accuracy() - 1.0).abs() < 1e-9);
    }

    #[test]
    fn test_room_accuracy_with_error() {
        let mut room = SimpleRoom::new(0);
        room.process(5.0);
        room.sum_squared_error = 4.0; // RMSE = sqrt(4/1) = 2
        room.predictions_made = 1;
        assert!((room.accuracy() - 0.0).abs() < 1e-9); // 1 - 2 clamped to 0
    }

    #[test]
    fn test_room_ema_blend() {
        let mut room = SimpleRoom::new(0);
        room.process(0.0);
        room.process(10.0);
        // Second reading: vibe should be between 0 and 10.
        assert!(room.vibe > 0.0 && room.vibe < 10.0);
    }

    // ---- Venue tests ----

    #[test]
    fn test_venue_new() {
        let v = Venue::new("test", 3);
        assert_eq!(v.rooms.len(), 3);
        assert!(v.personality.is_empty());
    }

    #[test]
    fn test_venue_vibe_empty() {
        let v = Venue::new("empty", 0);
        assert_eq!(v.venue_vibe(), 0.0);
    }

    #[test]
    fn test_venue_vibe_weighted() {
        let mut v = Venue::new("test", 2);
        v.rooms[0].vibe = 10.0;
        v.rooms[0].confidence = 0.9;
        v.rooms[1].vibe = 20.0;
        v.rooms[1].confidence = 0.1;
        let vv = v.venue_vibe();
        // weighted = 10*0.9 + 20*0.1 = 11, total_conf = 1.0, vv = 11
        assert!((vv - 11.0).abs() < 1e-9);
    }

    #[test]
    fn test_venue_process() {
        let mut v = Venue::new("test", 2);
        v.process(0, 5.0);
        assert_eq!(v.rooms[0].vibe, 5.0);
        assert_eq!(v.rooms[1].vibe, 0.0); // untouched
    }

    #[test]
    fn test_venue_snapshot() {
        let mut v = Venue::new("test", 1);
        v.process(0, 3.0);
        v.snapshot();
        assert_eq!(v.personality.len(), 1);
        assert!((v.personality[0] - 3.0).abs() < 1e-9);
    }

    #[test]
    fn test_venue_process_out_of_bounds() {
        let mut v = Venue::new("test", 1);
        v.process(5, 1.0); // should not panic
    }

    // ---- ConservationTracker tests ----

    #[test]
    fn test_conservation_balanced() {
        let mut ct = ConservationTracker::new();
        ct.record_input(10.0);
        ct.record_output(10.0);
        assert!(ct.is_conserved(0.01));
        assert_eq!(ct.conservation_error(), 0.0);
    }

    #[test]
    fn test_conservation_imbalanced() {
        let mut ct = ConservationTracker::new();
        ct.record_input(10.0);
        ct.record_output(5.0);
        assert!(!ct.is_conserved(0.1));
        assert!((ct.conservation_error() - 5.0).abs() < 1e-9);
    }

    #[test]
    fn test_conservation_default() {
        let ct = ConservationTracker::default();
        assert!(ct.is_conserved(0.0));
    }

    // ---- Experiment tests ----

    #[test]
    fn test_experiment_constant_star() {
        let config = ExperimentConfig {
            n_rooms: 3,
            n_observations: 50,
            topology: Topology::Star,
            signal: SignalType::Constant,
        };
        let result = run_experiment(config);
        assert!(result.conservation_error >= 0.0);
        assert!(result.avg_accuracy >= 0.0 && result.avg_accuracy <= 1.0);
        assert_eq!(result.venue_personality_len, 50);
    }

    #[test]
    fn test_experiment_sine_ring() {
        let config = ExperimentConfig {
            n_rooms: 4,
            n_observations: 80,
            topology: Topology::Ring,
            signal: SignalType::Sine,
        };
        let result = run_experiment(config);
        assert!(result.avg_accuracy >= 0.0);
        assert_eq!(result.venue_personality_len, 80);
    }

    #[test]
    fn test_experiment_spike_mesh() {
        let config = ExperimentConfig {
            n_rooms: 2,
            n_observations: 40,
            topology: Topology::Mesh,
            signal: SignalType::Spike,
        };
        let result = run_experiment(config);
        assert!(!result.phase_distribution.is_empty());
    }

    #[test]
    fn test_experiment_random_walk() {
        let config = ExperimentConfig {
            n_rooms: 3,
            n_observations: 60,
            topology: Topology::Ring,
            signal: SignalType::RandomWalk,
        };
        let result = run_experiment(config);
        assert!(result.venue_personality_len > 0);
    }

    #[test]
    fn test_experiment_default_config() {
        let config = ExperimentConfig::default();
        assert_eq!(config.n_rooms, 5);
        assert_eq!(config.n_observations, 100);
    }

    // ---- Serde roundtrip tests ----

    #[test]
    fn test_serde_room_phase() {
        let phase = RoomPhase::Stable;
        let json = serde_json::to_string(&phase).unwrap();
        let decoded: RoomPhase = serde_json::from_str(&json).unwrap();
        assert_eq!(phase, decoded);
    }

    #[test]
    fn test_serde_experiment_config() {
        let config = ExperimentConfig {
            n_rooms: 7,
            n_observations: 200,
            topology: Topology::Ring,
            signal: SignalType::Sine,
        };
        let json = serde_json::to_string(&config).unwrap();
        let decoded: ExperimentConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(config.n_rooms, decoded.n_rooms);
        assert_eq!(config.topology, decoded.topology);
    }
}
