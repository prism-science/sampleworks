"""Tests for the BioEmu2 flow-model wrapper.

These use a randomly initialized BioEmu2 model (see ``conftest.py``), so they check
featurization, atom bookkeeping, batching and gradient flow, not sample quality.
"""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from atomworks.enums import ChainType
from bioemu2 import Ligand, Protein, System
from bioemu2.structure.preparation import prepare_sampling_inputs
from biotite.structure import AtomArrayStack
from sampleworks.core.samplers.edm import AF3EDMSampler, EDMSamplerConfig
from sampleworks.core.samplers.schedule import NoiseScheduleConfig
from sampleworks.core.scalers.pure_guidance import PureGuidance
from sampleworks.core.scalers.step_scalers import DataSpaceDPSScaler
from sampleworks.models.bioemu2.sampler import bioemu2_edm_settings
from sampleworks.models.bioemu2.wrapper import (
    annotate_structure_for_bioemu2,
    BioEmu2Conditioning,
    BioEmu2Config,
    BioEmu2Wrapper,
    ligand_residues,
    model_atom_array_from_topology,
    resolve_msa,
    system_from_structure,
)
from sampleworks.models.protocol import FlowModelWrapper, GenerativeModelInput
from sampleworks.utils.atom_reconciler import AtomReconciler
from sampleworks.utils.msa import MSAManager
from sampleworks.utils.sequence import apply_sequence_override, expected_heavy_atom_count
from sampleworks.utils.structure_utils import process_structure_to_trajectory_input

from tests.mocks.losses import MockGradientLossFunction


def _offline(structure: dict, **kwargs) -> dict:
    """Annotate a structure so featurization never contacts the MSA server."""
    return annotate_structure_for_bioemu2(structure, use_msa_server=False, **kwargs)


def _conditioning(features: GenerativeModelInput[BioEmu2Conditioning]) -> BioEmu2Conditioning:
    assert features.conditioning is not None
    return features.conditioning


@pytest.fixture(scope="module")
def features_2yl0(
    tiny_bioemu2_wrapper: BioEmu2Wrapper, structure_2yl0_density: dict
) -> GenerativeModelInput[BioEmu2Conditioning]:
    return tiny_bioemu2_wrapper.featurize(_offline(structure_2yl0_density))


class TestSystemFromStructure:
    def test_protein_chain_uses_canonical_sequence(self, structure_2yl0_density: dict):
        system = system_from_structure(structure_2yl0_density)
        info = structure_2yl0_density["chain_info"]["A"]

        assert system.chain_ids == ["A"]
        (entity,) = system.entities
        assert isinstance(entity, Protein)
        assert entity.sequence == info["processed_entity_canonical_sequence"]

    def test_every_ligand_chain_is_modeled(self, structure_1vme: dict):
        chain_info = structure_1vme["chain_info"]
        ligand_chains = {
            chain_id
            for chain_id, info in chain_info.items()
            if info["chain_type"] == ChainType.NON_POLYMER
        }
        assert ligand_chains, "1vme_final should carry ligand chains"

        ligand_ids = {
            chain_id
            for entity in system_from_structure(structure_1vme).entities
            if isinstance(entity, Ligand)
            for chain_id in entity.asym_ids
        }
        assert ligand_ids == ligand_chains

    def test_multi_residue_ligand_chain_is_split(self, structure_2yl0: dict):
        """PDB files often put several hetero groups in one chain."""
        ligand_chains = {
            chain_id: list(info["res_name"])
            for chain_id, info in structure_2yl0["chain_info"].items()
            if info["chain_type"] == ChainType.NON_POLYMER and len(info["res_name"]) > 1
        }
        assert ligand_chains, "2YL0_single_001.pdb should have a multi-residue ligand chain"

        residues = ligand_residues(structure_2yl0)
        ligands = [
            e for e in system_from_structure(structure_2yl0).entities if isinstance(e, Ligand)
        ]
        assert len(ligands) == len(residues)
        for chain_id, res_names in ligand_chains.items():
            split = [ccd for input_chain, _, ccd in residues.values() if input_chain == chain_id]
            assert split == res_names
        assert all(len(asym_id) <= 4 for asym_id in residues)

    def test_sequence_override_carries_through(
        self, structure_5i09_density: dict, seq_5i09_deposited: str
    ):
        overridden = apply_sequence_override(structure_5i09_density, seq_5i09_deposited)
        (entity,) = system_from_structure(overridden).entities
        assert isinstance(entity, Protein)
        assert entity.sequence == seq_5i09_deposited

    def test_unsupported_chain_type_raises(self, structure_2yl0_density: dict):
        chain_info = {
            chain_id: {**info, "chain_type": ChainType.POLYPEPTIDE_D}
            for chain_id, info in structure_2yl0_density["chain_info"].items()
        }
        with pytest.raises(ValueError, match="does not support"):
            system_from_structure({**structure_2yl0_density, "chain_info": chain_info})


class TestModelAtomArray:
    def test_ligands_keep_input_identity_in_any_topology_order(self, structure_2yl0: dict):
        """BioEmu2 groups identical ligands, so its order can differ from the input's."""
        entities = list(system_from_structure(structure_2yl0).entities)
        topology, _ = prepare_sampling_inputs(System(entities=entities[::-1]), device="cpu")
        model = model_atom_array_from_topology(topology, structure_2yl0)
        struct = structure_2yl0["asym_unit"]
        struct = struct[0] if isinstance(struct, AtomArrayStack) else struct

        reconciler = AtomReconciler.from_arrays(model, struct)
        m_idx, s_idx = reconciler.predicted_indices.numpy(), reconciler.input_indices.numpy()
        ligand = model.hetero[m_idx]
        assert ligand.any()
        np.testing.assert_array_equal(model.res_id[m_idx][ligand], struct.res_id[s_idx][ligand])
        np.testing.assert_array_equal(model.res_name[m_idx][ligand], struct.res_name[s_idx][ligand])

    def test_unmatched_atoms_start_at_the_structure_not_the_origin(
        self,
        tiny_bioemu2_wrapper: BioEmu2Wrapper,
        structure_5i09_density: dict,
        seq_5i09_deposited: str,
    ):
        """Residues missing from the input get the structure centroid as their reference."""
        overridden = _offline(apply_sequence_override(structure_5i09_density, seq_5i09_deposited))
        features = tiny_bioemu2_wrapper.featurize(overridden)

        processed = process_structure_to_trajectory_input(
            structure=overridden,
            coords_from_prior=tiny_bioemu2_wrapper.initialize_from_prior(1, features),
            features=features,
            ensemble_size=1,
        )
        reference = processed.input_coords[0]  # (atoms, 3)
        unmatched = np.setdiff1d(
            np.arange(len(reference)), processed.reconciler.predicted_indices.numpy()
        )
        assert len(unmatched) > 0
        assert torch.isfinite(reference).all()
        asym_unit = overridden["asym_unit"]
        input_atoms = asym_unit[0] if isinstance(asym_unit, AtomArrayStack) else asym_unit
        centroid = np.nanmean(input_atoms.coord, axis=0)
        torch.testing.assert_close(
            reference[unmatched],
            torch.as_tensor(centroid, dtype=reference.dtype).expand(len(unmatched), 3),
        )
        # Loss inputs are built from the model atom array, which must stay finite.
        processed.to_loss_inputs()


def _seed_msa_cache(msa_manager: MSAManager, data: dict[str, str], rows: list[list[str]]) -> None:
    """Write the cache files ``msa_manager`` reads for ``data``, so no server is contacted.

    ``rows[i]`` holds the aligned sequences for the i-th entry of ``data``, query first.
    """
    hash_key = MSAManager._hash_arguments(data, "greedy")
    for index, sequences in enumerate(rows):
        csv_lines = ["key,sequence"] + [f"-1,{sequence}" for sequence in sequences]
        (msa_manager.msa_dir / f"{hash_key}_{index}.csv").write_text("\n".join(csv_lines))
        a3m = "".join(f">{hash_key}_{index}_{row}\n{seq}\n" for row, seq in enumerate(sequences))
        (msa_manager.msa_dir / f"{hash_key}_{index}.a3m").write_text(a3m)


@pytest.fixture
def offline_msa_manager(tmp_path: Path) -> MSAManager:
    """An MSA manager whose server is unreachable, so only its cache can answer."""
    return MSAManager(msa_cache_dir=tmp_path / "msa", msa_server_url="http://127.0.0.1:9")


class TestResolveMSA:
    def test_offline_uses_single_sequence(
        self, structure_2yl0_density: dict, offline_msa_manager: MSAManager
    ):
        system = system_from_structure(structure_2yl0_density)
        msa = resolve_msa(system, BioEmu2Config(use_msa_server=False), offline_msa_manager)
        sequence = structure_2yl0_density["chain_info"]["A"]["processed_entity_canonical_sequence"]
        assert msa.a3m("A") == f">query\n{sequence}\n"

    def test_a3m_path_is_loaded(
        self, structure_2yl0_density: dict, offline_msa_manager: MSAManager, tmp_path: Path
    ):
        system = system_from_structure(structure_2yl0_density)
        sequence = structure_2yl0_density["chain_info"]["A"]["processed_entity_canonical_sequence"]
        a3m = tmp_path / "query.a3m"
        a3m.write_text(f">query\n{sequence}\n>hit\n{sequence}\n")

        for msa_path in (a3m, {"A": str(a3m)}):
            msa = resolve_msa(system, BioEmu2Config(msa_path=msa_path), offline_msa_manager)
            assert msa.a3m("A") == a3m.read_text()

    def test_server_msa_comes_from_shared_cache(
        self, structure_2yl0_density: dict, offline_msa_manager: MSAManager
    ):
        system = system_from_structure(structure_2yl0_density)
        sequence = structure_2yl0_density["chain_info"]["A"]["processed_entity_canonical_sequence"]
        homolog = "G" + sequence[1:]
        _seed_msa_cache(offline_msa_manager, {"A": sequence}, [[sequence, homolog]])

        msa = resolve_msa(system, BioEmu2Config(), offline_msa_manager)

        assert msa.sequences == [sequence, homolog]

    def test_identical_chains_share_one_cached_msa(self, offline_msa_manager: MSAManager):
        sequence = "MKTAYIAKQR"
        homolog = "MKTGYIAKQR"
        system = System(entities=[Protein(sequence=sequence, asym_ids=["A", "B"])])
        _seed_msa_cache(offline_msa_manager, {"A": sequence}, [[sequence, homolog]])

        msa = resolve_msa(system, BioEmu2Config(), offline_msa_manager)

        assert msa.chain_ids == ["A", "B"]
        assert msa.a3m("A") == msa.a3m("B")
        assert msa.sequences == [sequence, homolog]


class TestFeaturize:
    def test_implements_flow_model_wrapper(self, tiny_bioemu2_wrapper: BioEmu2Wrapper):
        assert isinstance(tiny_bioemu2_wrapper, FlowModelWrapper)

    def test_conditioning_describes_model_atoms(
        self, features_2yl0: GenerativeModelInput[BioEmu2Conditioning]
    ):
        cond = _conditioning(features_2yl0)

        assert cond.num_atoms == cond.topology.n_atoms == len(cond.model_atom_array)
        assert cond.num_padded_atoms % 32 == 0
        assert cond.num_padded_atoms >= cond.num_atoms
        assert cond.true_atom_array is not None

        topology_names = [atom.name for atom in cond.topology.atoms]
        np.testing.assert_array_equal(cond.model_atom_array.atom_name, topology_names)
        assert np.all(cond.model_atom_array.occupancy == 1.0)

    def test_input_atoms_reconcile_except_modified_residues_and_oxt(
        self, features_2yl0: GenerativeModelInput[BioEmu2Conditioning]
    ):
        """BioEmu2 models canonical residues without OXT; everything else must match."""
        cond = _conditioning(features_2yl0)
        model, struct = cond.model_atom_array, cond.true_atom_array
        reconciler = AtomReconciler.from_arrays(model, struct)

        unmatched = np.setdiff1d(np.arange(len(struct)), reconciler.input_indices.numpy())
        model_res_names = dict(zip(model.res_id.tolist(), model.res_name.tolist()))
        for index in unmatched:
            is_oxt = struct.atom_name[index] == "OXT"
            in_modified_residue = model_res_names.get(int(struct.res_id[index])) != str(
                struct.res_name[index]
            )
            assert is_oxt or in_modified_residue, (
                f"unexpected unmatched atom {struct.res_name[index]}{struct.res_id[index]}:"
                f"{struct.atom_name[index]}"
            )

    def test_model_residue_ids_follow_input_numbering(
        self, features_2yl0: GenerativeModelInput[BioEmu2Conditioning], structure_2yl0_density: dict
    ):
        cond = _conditioning(features_2yl0)
        listed = [int(r) for r in structure_2yl0_density["chain_info"]["A"]["res_id"]]
        assert sorted(set(cond.model_atom_array.res_id.tolist())) == sorted(listed)

    def test_mode_is_recorded(
        self, tiny_bioemu2_wrapper: BioEmu2Wrapper, structure_2yl0_density: dict
    ):
        features = tiny_bioemu2_wrapper.featurize(
            _offline(structure_2yl0_density, mode="structure")
        )
        assert _conditioning(features).mode == "structure"

    def test_full_sequence_override_models_every_residue(
        self,
        tiny_bioemu2_wrapper: BioEmu2Wrapper,
        structure_5i09_density: dict,
        seq_5i09_deposited: str,
    ):
        overridden = apply_sequence_override(structure_5i09_density, seq_5i09_deposited)
        cond = _conditioning(tiny_bioemu2_wrapper.featurize(_offline(overridden)))

        expected = expected_heavy_atom_count(seq_5i09_deposited)
        assert expected <= cond.num_atoms <= expected + 1  # +1 for a C-terminal OXT

        reconciler = AtomReconciler.from_arrays(cond.model_atom_array, cond.true_atom_array)
        assert reconciler.n_common > 0.95 * reconciler.n_input


class TestStep:
    def test_shape_dtype_and_batch_sizes(
        self,
        tiny_bioemu2_wrapper: BioEmu2Wrapper,
        features_2yl0: GenerativeModelInput[BioEmu2Conditioning],
    ):
        num_atoms = _conditioning(features_2yl0).num_atoms
        for batch_size in (1, 3):
            x_t = 16.0 * tiny_bioemu2_wrapper.initialize_from_prior(batch_size, features_2yl0)
            x0 = tiny_bioemu2_wrapper.step(x_t, torch.tensor(16.0), features=features_2yl0)
            assert x0.shape == (batch_size, num_atoms, 3)
            assert x0.dtype == torch.float32
            assert torch.isfinite(x0).all()

    def test_samples_are_denoised_independently(
        self,
        tiny_bioemu2_wrapper: BioEmu2Wrapper,
        features_2yl0: GenerativeModelInput[BioEmu2Conditioning],
    ):
        """FK steering re-runs single particles; a sample must not depend on its batch."""
        x_t = 16.0 * tiny_bioemu2_wrapper.initialize_from_prior(3, features_2yl0)
        batched = tiny_bioemu2_wrapper.step(x_t, torch.tensor(8.0), features=features_2yl0)
        alone = tiny_bioemu2_wrapper.step(x_t[1:2], torch.tensor(8.0), features=features_2yl0)
        torch.testing.assert_close(batched[1:2], alone, rtol=1e-4, atol=1e-4)

    def test_scalar_and_per_sample_sigma_agree(
        self,
        tiny_bioemu2_wrapper: BioEmu2Wrapper,
        features_2yl0: GenerativeModelInput[BioEmu2Conditioning],
    ):
        x_t = 16.0 * tiny_bioemu2_wrapper.initialize_from_prior(2, features_2yl0)
        scalar = tiny_bioemu2_wrapper.step(x_t, 5.0, features=features_2yl0)
        per_sample = tiny_bioemu2_wrapper.step(
            x_t, torch.tensor([5.0, 5.0]), features=features_2yl0
        )
        torch.testing.assert_close(scalar, per_sample)

        mixed = tiny_bioemu2_wrapper.step(x_t, torch.tensor([5.0, 50.0]), features=features_2yl0)
        torch.testing.assert_close(mixed[:1], scalar[:1])
        assert not torch.allclose(mixed[1:], scalar[1:])

    def test_gradients_reach_coordinates(
        self,
        tiny_bioemu2_wrapper: BioEmu2Wrapper,
        features_2yl0: GenerativeModelInput[BioEmu2Conditioning],
    ):
        x_t = (16.0 * tiny_bioemu2_wrapper.initialize_from_prior(2, features_2yl0)).requires_grad_()
        tiny_bioemu2_wrapper.step(x_t, torch.tensor(4.0), features=features_2yl0).sum().backward()
        assert x_t.grad is not None
        assert torch.isfinite(x_t.grad).all()
        assert x_t.grad.abs().sum() > 0

    def test_gradients_reach_trunk_embeddings(
        self,
        tiny_bioemu2_wrapper: BioEmu2Wrapper,
        features_2yl0: GenerativeModelInput[BioEmu2Conditioning],
    ):
        """Latent optimization updates the trunk single and pair representations."""
        cond = _conditioning(features_2yl0)
        single = cond.single.detach().clone().requires_grad_()
        pair = cond.pair.detach().clone().requires_grad_()
        features = GenerativeModelInput(conditioning=replace(cond, single=single, pair=pair))

        x_t = 16.0 * tiny_bioemu2_wrapper.initialize_from_prior(1, features)
        tiny_bioemu2_wrapper.step(x_t, torch.tensor(4.0), features=features).sum().backward()
        for latent in (single, pair):
            assert latent.grad is not None
            assert latent.grad.abs().sum() > 0

    def test_replaced_pair_reaches_output_without_grad(
        self,
        tiny_bioemu2_wrapper: BioEmu2Wrapper,
        features_2yl0: GenerativeModelInput[BioEmu2Conditioning],
    ):
        """IT-opt's final pass samples with optimized latents under no_grad; they must count."""
        cond = _conditioning(features_2yl0)
        x_t = 16.0 * tiny_bioemu2_wrapper.initialize_from_prior(1, features_2yl0)
        perturbed = cond.pair + 3 * cond.pair.std() * torch.randn_like(cond.pair)
        with torch.no_grad():
            reference = tiny_bioemu2_wrapper.step(x_t, 4.0, features=features_2yl0)
            same = tiny_bioemu2_wrapper.step(
                x_t, 4.0, features=GenerativeModelInput(conditioning=replace(cond))
            )
            moved = tiny_bioemu2_wrapper.step(
                x_t, 4.0, features=GenerativeModelInput(conditioning=replace(cond, pair=perturbed))
            )
        torch.testing.assert_close(same, reference)
        assert not torch.allclose(moved, reference)

    def test_replaced_single_rebuilds_static_context(
        self,
        tiny_bioemu2_wrapper: BioEmu2Wrapper,
        features_2yl0: GenerativeModelInput[BioEmu2Conditioning],
    ):
        """IT-opt on single must see the static context built from the optimized single."""
        cond = _conditioning(features_2yl0)
        perturbed = cond.single + 3 * cond.single.std() * torch.randn_like(cond.single)
        swapped = replace(cond, single=perturbed)
        rebuilt_context = tiny_bioemu2_wrapper.model.compute_static_context(
            cond.batch, swapped.trunk_embeddings, multiplicity=1
        )
        rebuilt = replace(
            swapped,
            static_context=rebuilt_context,
            static_context_source=(perturbed, *cond.static_context_source[1:]),
        )
        x_t = 16.0 * tiny_bioemu2_wrapper.initialize_from_prior(1, features_2yl0)
        with torch.no_grad():
            from_swap = tiny_bioemu2_wrapper.step(
                x_t, 4.0, features=GenerativeModelInput(conditioning=swapped)
            )
            from_rebuilt = tiny_bioemu2_wrapper.step(
                x_t, 4.0, features=GenerativeModelInput(conditioning=rebuilt)
            )
        torch.testing.assert_close(from_swap, from_rebuilt)

    def test_requires_features(self, tiny_bioemu2_wrapper: BioEmu2Wrapper):
        with pytest.raises(ValueError, match="features"):
            tiny_bioemu2_wrapper.step(torch.zeros(1, 4, 3), torch.tensor(1.0))


class TestInitializeFromPrior:
    def test_shape_from_features(
        self,
        tiny_bioemu2_wrapper: BioEmu2Wrapper,
        features_2yl0: GenerativeModelInput[BioEmu2Conditioning],
    ):
        prior = tiny_bioemu2_wrapper.initialize_from_prior(4, features_2yl0)
        assert prior.shape == (4, _conditioning(features_2yl0).num_atoms, 3)

    def test_explicit_shape(self, tiny_bioemu2_wrapper: BioEmu2Wrapper):
        assert tiny_bioemu2_wrapper.initialize_from_prior(2, shape=(10, 3)).shape == (2, 10, 3)
        with pytest.raises(ValueError, match="shape"):
            tiny_bioemu2_wrapper.initialize_from_prior(2, shape=(10, 4))

    def test_requires_features_or_shape(self, tiny_bioemu2_wrapper: BioEmu2Wrapper):
        with pytest.raises(ValueError, match="features or shape"):
            tiny_bioemu2_wrapper.initialize_from_prior(2)


class TestEdmSettings:
    @pytest.mark.parametrize(("mode", "step_scale"), [("equilibrium", 1.0), ("structure", 1.5)])
    def test_uses_checkpoint_schedule_and_bioemu2_defaults(
        self, tiny_bioemu2_wrapper: BioEmu2Wrapper, mode, step_scale
    ):
        schedule = tiny_bioemu2_wrapper.model.edm_schedule
        settings = bioemu2_edm_settings(tiny_bioemu2_wrapper, mode)

        assert settings["schedule"] == NoiseScheduleConfig(
            sigma_data=schedule.sigma_data, s_max=schedule.sigma_max, s_min=schedule.sigma_min
        )
        assert (settings["gamma_0"], settings["gamma_min"], settings["noise_scale"]) == (
            0.8,
            1.0,
            1.0,
        )
        assert settings["step_scale"] == step_scale

    def test_settings_are_valid_edm_sampler_config_kwargs(
        self, tiny_bioemu2_wrapper: BioEmu2Wrapper
    ):
        """The settings spread into EDMSamplerConfig, and callers can override any field."""
        config = EDMSamplerConfig(
            **{**bioemu2_edm_settings(tiny_bioemu2_wrapper), "gamma_min": 0.0, "step_scale": 2.0}
        )
        assert (config.gamma_min, config.step_scale) == (0.0, 2.0)


def test_guided_sampling_runs_end_to_end(
    tiny_bioemu2_wrapper: BioEmu2Wrapper, structure_5i09_density: dict, seq_5i09_deposited: str
):
    """A short guided run, with residues the input lacks, returns finite structures."""
    structure = _offline(apply_sequence_override(structure_5i09_density, seq_5i09_deposited))
    out = PureGuidance(ensemble_size=2, num_steps=3).sample(
        structure=structure,
        model=tiny_bioemu2_wrapper,
        sampler=AF3EDMSampler(
            config=EDMSamplerConfig(
                **bioemu2_edm_settings(tiny_bioemu2_wrapper), alignment_reverse_diffusion=True
            )
        ),
        step_scaler=DataSpaceDPSScaler(step_size=0.1),
        loss_function=MockGradientLossFunction(),
    )
    final = torch.as_tensor(out.final_state)
    assert final.shape[0] == 2
    assert torch.isfinite(final).all()
