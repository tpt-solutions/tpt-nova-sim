// SPDX-License-Identifier: MIT OR Apache-2.0
//! Hardware-in-the-loop style demo: stream recorded IMU rows on a background thread, bind them
//! into component fields, and advance a 1 kHz simulation one tick per row.
//!
//! The simulation consumes chunks with the blocking `next_chunk`, so the order of work is fixed
//! by the data, not by thread timing. Using the non-blocking `dataset_stream_system` here would
//! make results depend on when chunks arrive.
//!
//! Run with: `cargo run -p tpt-nova-sim-datasets --example hil_stream`

use std::fmt::Write as _;

use tpt_nova_sim_datasets::{CsvReader, DataBinding, DatasetStream, FieldStore, data_bind_system};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // A 2 s recording at 1 kHz with a sinusoidal acceleration on x.
    let mut csv = String::from("t,ax,ay,az\n");
    for i in 0..2000 {
        let t = f64::from(i) * 0.001;
        let _ = writeln!(
            csv,
            "{t:.3},{:.6},0.0,{:.6}",
            (2.0 * std::f64::consts::PI * t).sin(),
            9.81
        );
    }
    let reader = CsvReader::parse(&csv)?;

    let bindings = vec![DataBinding {
        source_entity: 3,
        target_component: "ImuSensor".into(),
        mapping: [
            ("ax".to_string(), "accel_x".to_string()),
            ("az".to_string(), "accel_z".to_string()),
        ]
        .into_iter()
        .collect(),
    }];

    let mut stream = DatasetStream::spawn(Box::new(reader), 128);
    let mut store = FieldStore::new();
    let mut tick: u64 = 0;
    let mut peak_ax: f64 = 0.0;
    while let Some(chunk) = stream.next_chunk() {
        for row in chunk? {
            data_bind_system(&bindings, &row, &mut store)?;
            peak_ax = peak_ax.max(row["ax"].abs());
            tick += 1;
        }
    }
    let last = &store[&(3, "ImuSensor".to_string())];
    println!("streamed {tick} ticks; peak |ax| = {peak_ax:.3} m/s^2");
    println!(
        "last bound fields: accel_x = {:.6}, accel_z = {:.6}",
        last["accel_x"], last["accel_z"]
    );
    Ok(())
}
