from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from xml.etree import ElementTree as ET

from jsonschema import Draft202012Validator

from materialdft.parsers.vasprun import extract_effective_settings_from_vasprun, parse_vasprun_output


REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURES = REPO_ROOT / "tests" / "fixtures"
SCHEMA = REPO_ROOT / "schema" / "contract.schema.json"


def _load(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


class VasprunParserTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.validator = Draft202012Validator(_load(SCHEMA))

    def _run_fixture(self, fixture_name: str):
        fixture_dir = FIXTURES / fixture_name
        base = _load(fixture_dir / "base_manifest.json")
        expected = _load(fixture_dir / "expected.json")

        atom_count = len(base["input"]["structure"]["atoms"])
        output = parse_vasprun_output(
            vasprun_path=fixture_dir / "vasprun.xml",
            mode=base["mode"],
            settings=base["input"]["settings"],
            atom_count=atom_count,
        )
        base["output"] = output

        errors = sorted(self.validator.iter_errors(base), key=lambda e: list(e.path))
        if errors:
            joined = "\n".join(f"/{'/'.join(str(x) for x in err.path)}: {err.message}" for err in errors)
            self.fail(f"Schema validation failed for fixture {fixture_name}:\n{joined}")

        return output, expected

    def test_static_converged(self) -> None:
        output, expected = self._run_fixture("static_converged")
        self.assertEqual(output["status"], expected["status"])
        self.assertEqual(output["converged_electronic"], expected["converged_electronic"])
        self.assertEqual(output["electronic_stop_reason"], expected["electronic_stop_reason"])
        self.assertEqual(output["scf_steps"], expected["scf_steps"])
        self.assertAlmostEqual(output["energy_free_ev"], expected["energy_free_ev"], places=8)
        self.assertAlmostEqual(output["energy_no_entropy_ev"], expected["energy_no_entropy_ev"], places=8)
        self.assertAlmostEqual(output["energy_sigma0_ev"], expected["energy_sigma0_ev"], places=8)
        self.assertEqual(output["energy_per_atom_kind"], expected["energy_per_atom_kind"])
        self.assertAlmostEqual(output["energy_per_atom_ev"], expected["energy_per_atom_ev"], places=8)
        self.assertEqual(len(output["forces_ev_per_a"]), expected["forces_len"])
        self.assertEqual(output["stress_convention"], expected["stress_convention"])

    def test_archived_static_vasprun_sample_contains_parser_critical_fields(self) -> None:
        sample = REPO_ROOT / "docs" / "kb_sources" / "samples" / "vasprun_S04_static_metal_bulk_fd_010.xml"
        tree = ET.parse(sample)
        root = tree.getroot()

        self.assertEqual(root.tag, "modeling")
        self.assertIsNotNone(root.find("./generator"))
        self.assertIsNotNone(root.find("./incar"))
        self.assertIsNotNone(root.find("./parameters"))
        self.assertIsNotNone(root.find("./atominfo"))
        self.assertIsNotNone(root.find("./structure[@name='initialpos']/crystal/varray[@name='basis']"))
        self.assertIsNotNone(root.find("./structure[@name='finalpos']/crystal/varray[@name='basis']"))
        self.assertIsNotNone(root.find("./calculation/scstep/energy/i[@name='e_fr_energy']"))
        self.assertIsNotNone(root.find("./calculation/energy/i[@name='e_fr_energy']"))
        self.assertIsNotNone(root.find("./calculation/energy/i[@name='e_wo_entrp']"))
        self.assertIsNotNone(root.find("./calculation/energy/i[@name='e_0_energy']"))
        self.assertIsNotNone(root.find("./calculation/varray[@name='forces']"))
        self.assertIsNotNone(root.find("./calculation/varray[@name='stress']"))
        self.assertIsNotNone(root.find("./calculation/eigenvalues/array"))
        self.assertIsNotNone(root.find("./calculation/dos/i[@name='efermi']"))

        atom_rows = root.findall("./atominfo/array[@name='atoms']/set/rc")
        output = parse_vasprun_output(
            vasprun_path=sample,
            mode="static",
            settings={"nelm": 200},
            atom_count=len(atom_rows),
        )
        self.assertEqual(output["status"], "ok")
        self.assertGreater(output["scf_steps"], 0)
        self.assertEqual(len(output["forces_ev_per_a"]), len(atom_rows))
        self.assertIn("stress_kbar", output)

    def test_relax_converged(self) -> None:
        output, expected = self._run_fixture("relax_converged")
        self.assertEqual(output["status"], expected["status"])
        self.assertEqual(output["converged_electronic"], expected["converged_electronic"])
        self.assertEqual(output["electronic_stop_reason"], expected["electronic_stop_reason"])
        self.assertEqual(output["converged_ionic"], expected["converged_ionic"])
        self.assertEqual(output["ionic_stop_reason"], expected["ionic_stop_reason"])
        self.assertEqual(output["scf_steps"], expected["scf_steps"])
        self.assertEqual(output["ionic_steps"], expected["ionic_steps"])
        self.assertEqual(output["energy_per_atom_kind"], expected["energy_per_atom_kind"])
        self.assertAlmostEqual(output["energy_per_atom_ev"], expected["energy_per_atom_ev"], places=8)
        self.assertEqual(len(output["forces_ev_per_a"]), expected["forces_len"])
        self.assertEqual(output["stress_convention"], expected["stress_convention"])
        self.assertEqual(output["final_structure"]["atoms"][1]["position"], expected["final_second_atom"])

    def test_scf_unconverged(self) -> None:
        output, expected = self._run_fixture("scf_unconverged")
        self.assertEqual(output["status"], expected["status"])
        self.assertEqual(output["converged_electronic"], expected["converged_electronic"])
        self.assertEqual(output["electronic_stop_reason"], expected["electronic_stop_reason"])
        self.assertEqual(output["scf_steps"], expected["scf_steps"])
        self.assertEqual(output["error"]["type"], expected["error_type"])
        self.assertEqual(output["error"]["stage"], expected["error_stage"])
        self.assertEqual(output["energy_per_atom_kind"], expected["energy_per_atom_kind"])
        self.assertAlmostEqual(output["energy_per_atom_ev"], expected["energy_per_atom_ev"], places=8)

    def test_relax_at_nsw_force_converged(self) -> None:
        output, expected = self._run_fixture("relax_at_nsw_force_converged")
        self.assertEqual(output["status"], expected["status"])
        self.assertEqual(output["converged_ionic"], expected["converged_ionic"])
        self.assertEqual(output["ionic_stop_reason"], expected["ionic_stop_reason"])
        self.assertEqual(output["ionic_steps"], expected["ionic_steps"])
        self.assertEqual(output["scf_steps"], expected["scf_steps"])

    def test_static_with_pstress(self) -> None:
        output, expected = self._run_fixture("static_with_pstress")
        self.assertEqual(output["status"], expected["status"])
        self.assertEqual(output["converged_electronic"], expected["converged_electronic"])
        self.assertEqual(output["electronic_stop_reason"], expected["electronic_stop_reason"])
        self.assertEqual(output["scf_steps"], expected["scf_steps"])
        self.assertAlmostEqual(output["enthalpy_correction_ev"], expected["enthalpy_correction_ev"], places=12)

    def test_default_nelm_and_algo_fallback(self) -> None:
        scsteps = "\n".join("<scstep><energy><i name='e_fr_energy'>-1.0</i></energy></scstep>" for _ in range(60))
        xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<modeling>
  <parameters>
    <separator name="electronic">
      <i name="ALGO" type="string">Fast</i>
      <i name="EDIFF" type="float">1E-06</i>
      <i name="ISMEAR" type="int">0</i>
    </separator>
  </parameters>
  <calculation>
    {scsteps}
    <energy>
      <i name="e_fr_energy">-1.0</i>
      <i name="e_wo_entrp">-0.9</i>
      <i name="e_0_energy">-0.95</i>
    </energy>
    <varray name="forces">
      <v>0.0 0.0 0.0</v>
    </varray>
  </calculation>
</modeling>
"""
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "vasprun.xml"
            path.write_text(xml, encoding="utf-8")

            output = parse_vasprun_output(
                vasprun_path=path,
                mode="static",
                settings={},
                atom_count=1,
            )

        self.assertEqual(output["status"], "error")
        self.assertFalse(output["converged_electronic"])
        self.assertEqual(output["electronic_stop_reason"], "nelm_reached_unconverged")
        self.assertEqual(output["scf_steps"], 60)
        self.assertEqual(output["error"]["type"], "SCF_NOT_CONVERGED")
        self.assertIn("ALGO=Fast", output["error"]["message"])

    def test_extract_effective_settings_from_vasprun_defaults_and_xml_values(self) -> None:
        xml = """<?xml version="1.0" encoding="UTF-8"?>
<modeling>
  <parameters>
    <separator name="electronic">
      <i name="PREC" type="string">Accurate</i>
    </separator>
    <separator name="electronic projectors">
      <i name="LREAL" type="logical"> T </i>
    </separator>
  </parameters>
  <calculation>
    <energy>
      <i name="e_fr_energy">-1.0</i>
      <i name="e_wo_entrp">-0.9</i>
      <i name="e_0_energy">-0.95</i>
    </energy>
    <varray name="forces">
      <v>0.0 0.0 0.0</v>
    </varray>
  </calculation>
</modeling>
"""
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "vasprun.xml"
            path.write_text(xml, encoding="utf-8")
            effective = extract_effective_settings_from_vasprun(path, settings={})

        self.assertEqual(effective["prec_effective"], "Accurate")
        self.assertEqual(effective["lreal_effective"], "True")

    def test_extract_effective_settings_from_vasprun_falls_back_to_defaults(self) -> None:
        xml = """<?xml version="1.0" encoding="UTF-8"?>
<modeling>
  <calculation>
    <energy>
      <i name="e_fr_energy">-1.0</i>
      <i name="e_wo_entrp">-0.9</i>
      <i name="e_0_energy">-0.95</i>
    </energy>
    <varray name="forces">
      <v>0.0 0.0 0.0</v>
    </varray>
  </calculation>
</modeling>
"""
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "vasprun.xml"
            path.write_text(xml, encoding="utf-8")
            effective = extract_effective_settings_from_vasprun(path, settings={})

        self.assertEqual(effective["prec_effective"], "Normal")
        self.assertEqual(effective["lreal_effective"], "False")


if __name__ == "__main__":
    unittest.main()
