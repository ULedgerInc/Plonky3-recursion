//! Recursive verification of a salted hiding proof whose batch phase grinds a proof-of-work
//! witness.

use p3_batch_stark::{
    BatchProof, BatchVerificationError, CommonData, ProverData, StarkInstance, VerificationError,
    prove_batch, verify_batch,
};
use p3_circuit::ops::{generate_poseidon2_trace, generate_recompose_trace};
use p3_circuit::{Circuit, CircuitBuilder, CircuitError, NonPrimitiveOpId};
use p3_fri::verifier::{FriError, PowPhase};
use p3_lookup::logup::LogUpGadget;
use p3_poseidon2_circuit_air::KoalaBearD4Width16;
use p3_recursion::pcs::fri::{FriVerifierParams, MerkleCapTargets};
use p3_recursion::pcs::{FriQueryPaths, set_fri_mmcs_private_data};
use p3_recursion::{BatchStarkVerifierInputsBuilder, Poseidon2Config, verify_batch_circuit};
use p3_test_utils::koala_bear_params::*;

use crate::common::ShortBatchGrind;
use crate::zk_hiding_mmcs::{
    AddAir, InnerFriZk, MyConfigZk, generate_add_trace, restore_salted_query_paths,
    salted_hiding_pcs,
};

const BATCH_POW_BITS: usize = 3;

type VerifierInputs =
    BatchStarkVerifierInputsBuilder<MyConfigZk, MerkleCapTargets<F, DIGEST_ELEMS>, InnerFriZk>;

/// The recursive verifier circuit for a one-instance `AddAir` batch proof, with the targets
/// needed to run it on any proof of that shape.
struct VerifierCircuit {
    circuit: Circuit<Challenge>,
    inputs: VerifierInputs,
    mmcs_op_ids: Vec<NonPrimitiveOpId>,
}

impl VerifierCircuit {
    fn build(
        config: &MyConfigZk,
        fri_verifier_params: &FriVerifierParams,
        proof: &BatchProof<MyConfigZk>,
        common: &CommonData<MyConfigZk>,
    ) -> Self {
        let mut circuit_builder = CircuitBuilder::new();
        circuit_builder.enable_poseidon2_perm::<KoalaBearD4Width16, _>(
            generate_poseidon2_trace::<Challenge, KoalaBearD4Width16>,
            default_koalabear_poseidon2_16(),
        );
        circuit_builder.enable_recompose::<F>(generate_recompose_trace::<F, Challenge>);
        let inputs = VerifierInputs::allocate(&mut circuit_builder, proof, common, &[0])
            .expect("the proof has a one-instance batch shape");
        let mmcs_op_ids = verify_batch_circuit::<_, _, _, _, _, _, _, WIDTH, RATE>(
            config,
            &[AddAir],
            &mut circuit_builder,
            &inputs.proof_targets,
            &inputs.air_public_targets,
            fri_verifier_params,
            &inputs.common_data,
            &LogUpGadget::new(),
            Poseidon2Config::KOALA_BEAR_D4_W16,
        )
        .expect("the verifier gadgets are added to the circuit");
        Self {
            circuit: circuit_builder
                .build()
                .expect("the circuit builder lowers the verifier circuit"),
            inputs,
            mmcs_op_ids,
        }
    }

    fn run(
        &self,
        proof: &BatchProof<MyConfigZk>,
        pvs: &[Vec<F>],
        common: &CommonData<MyConfigZk>,
        query_paths: &[FriQueryPaths<F, DIGEST_ELEMS>],
    ) -> Result<(), CircuitError> {
        let (public_inputs, private_inputs) = self.inputs.pack_values(pvs, proof, common);
        let mut runner = self.circuit.runner();
        runner.set_public_inputs(&public_inputs)?;
        runner.set_private_inputs(&private_inputs)?;
        set_fri_mmcs_private_data::<F, Challenge, DIGEST_ELEMS>(
            &mut runner,
            &self.mmcs_op_ids,
            query_paths,
            Poseidon2Config::KOALA_BEAR_D4_W16,
        )
        .expect("restored paths have the circuit's MMCS shape");
        runner.run().map(drop)
    }
}

/// An honest salted `AddAir` proof at `BATCH_POW_BITS`, with the configuration and prover data
/// that made it.
fn honest_proof() -> (MyConfigZk, ProverData<MyConfigZk>, BatchProof<MyConfigZk>) {
    let trace = generate_add_trace::<F>(1 << 6);
    let (pcs, _) = salted_hiding_pcs(BATCH_POW_BITS, 11, 1);
    let config = MyConfigZk::new(pcs, Challenger::new(default_koalabear_poseidon2_16()));
    let instances = vec![StarkInstance {
        air: &AddAir,
        trace: &trace,
        public_values: vec![],
    }];
    let prover_data = ProverData::from_instances(&config, &instances).unwrap();
    let proof = prove_batch(&config, &instances, &prover_data).unwrap();
    (config, prover_data, proof)
}

/// The configuration and in-circuit parameters the recursive verifier is built with.
fn verifier_setup() -> (MyConfigZk, FriVerifierParams) {
    let (pcs, fri_verifier_params) = salted_hiding_pcs(BATCH_POW_BITS, 22, 2);
    let config = MyConfigZk::new(pcs, Challenger::new(default_koalabear_poseidon2_16()));
    (config, fri_verifier_params)
}

/// The salted hiding path proves and verifies with a batch grind, natively and in the circuit.
#[test]
fn salted_hiding_proof_with_batch_pow_is_accepted() {
    let pvs = vec![vec![]];
    let (config, prover_data, proof) = honest_proof();
    let common = &prover_data.common;

    verify_batch(&config, &[AddAir], &proof, &pvs, common)
        .expect("an honest salted proof with a batch grind verifies natively");

    let (verifier_config, fri_verifier_params) = verifier_setup();
    assert_eq!(fri_verifier_params.batch_pow_bits(), BATCH_POW_BITS);
    let circuit = VerifierCircuit::build(&verifier_config, &fri_verifier_params, &proof, common);
    let query_paths = restore_salted_query_paths(
        &verifier_config,
        &proof,
        &pvs,
        common,
        BATCH_POW_BITS,
        BATCH_POW_BITS,
    );
    circuit
        .run(&proof, &pvs, common, &query_paths)
        .expect("the verifier circuit accepts an honest salted proof with a batch grind");
}

/// The verifier circuit checks a hiding child's batch witness at the batch difficulty: an
/// otherwise consistent salted proof whose batch witness meets one bit fewer is refused.
#[test]
fn salted_hiding_proof_with_batch_pow_one_bit_short_is_refused() {
    let pvs = vec![vec![]];
    let (config, prover_data, honest) = honest_proof();
    let common = &prover_data.common;

    let (verifier_config, fri_verifier_params) = verifier_setup();
    assert_eq!(fri_verifier_params.batch_pow_bits(), BATCH_POW_BITS);
    assert!(fri_verifier_params.commit_pow_bits() < BATCH_POW_BITS);
    assert!(fri_verifier_params.query_pow_bits() < BATCH_POW_BITS);

    let (short_pcs, _) = salted_hiding_pcs(BATCH_POW_BITS, 11, 1);
    let short_config = StarkConfig::new(
        short_pcs,
        ShortBatchGrind {
            inner: Challenger::new(default_koalabear_poseidon2_16()),
            batch_pow_bits: BATCH_POW_BITS,
        },
    );
    let trace = generate_add_trace::<F>(1 << 6);
    let short_instances = vec![StarkInstance {
        air: &AddAir,
        trace: &trace,
        public_values: vec![],
    }];
    let short_prover_data = ProverData::from_instances(&short_config, &short_instances).unwrap();
    let BatchProof {
        commitments,
        opened_values,
        opening_proof,
        lookup_terminals,
        degree_bits,
        lookup_pow_witness,
        ood_pow_witness,
    } = prove_batch(&short_config, &short_instances, &short_prover_data).unwrap();
    let short = BatchProof::<MyConfigZk> {
        commitments,
        opened_values,
        opening_proof,
        lookup_terminals,
        degree_bits,
        lookup_pow_witness,
        ood_pow_witness,
    };

    let native_error = verify_batch(&config, &[AddAir], &short, &pvs, common)
        .expect_err("a batch witness one bit short fails native verification");
    assert!(
        matches!(
            native_error,
            BatchVerificationError::Verification(VerificationError::InvalidOpeningArgument(
                FriError::InvalidPowWitness(PowPhase::Batch)
            ))
        ),
        "{native_error:?}"
    );

    let circuit = VerifierCircuit::build(&verifier_config, &fri_verifier_params, &honest, common);

    // The native replay that restores the paths checks the batch witness too, so it is told the
    // witness's own difficulty; the transcript stays bound to the full one.
    let short_paths = restore_salted_query_paths(
        &verifier_config,
        &short,
        &pvs,
        common,
        BATCH_POW_BITS,
        BATCH_POW_BITS - 1,
    );
    let rejection = circuit
        .run(&short, &pvs, common, &short_paths)
        .expect_err("the verifier circuit refuses a batch witness one bit short");
    assert!(
        matches!(rejection, CircuitError::WitnessConflict { .. }),
        "{rejection:?}"
    );

    let honest_paths = restore_salted_query_paths(
        &verifier_config,
        &honest,
        &pvs,
        common,
        BATCH_POW_BITS,
        BATCH_POW_BITS,
    );
    circuit
        .run(&honest, &pvs, common, &honest_paths)
        .expect("the same circuit accepts the honest proof");
}
