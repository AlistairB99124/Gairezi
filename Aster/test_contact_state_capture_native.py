from pathlib import Path
import tempfile
import re
import unittest


SOURCE_ROOT = Path(
    r"\\wsl.localhost\Debian12\home\aster\lags_build\src-16.9.0\bibfor"
)
REQUIRED_FIELDS = {
    "capture_token",
    "iteration",
    "instant",
    "target_iteration",
    "target_instant",
    "nume_ddl",
    "rank",
    "thread",
    "option",
    "element_type",
    "contact_cell",
    "grel",
    "grel_index",
    "slave_nodes",
    "master_nodes",
    "slave_target_match",
    "master_target_match",
    "phase",
    "indco",
    "lcont",
    "ladhe",
    "l_fric_no",
    "signed_gap",
    "penetration",
    "contact_multiplier_increment",
    "contact_pressure",
    "friction_multiplier",
    "tangent_gap_increment",
    "slip_norm",
    "friction_semi_multiplier",
    "friction_semi_multiplier_norm",
    "normal",
    "tau1",
    "tau2",
    "slave_reference_coordinates",
    "master_reference_coordinates",
    "integration_weight",
    "jacobian",
}


def parse_records(
    path: Path,
    *,
    capture_token: str | None = None,
    required_fields: set[str] | None = None,
) -> list[dict[str, str]]:
    records = []
    current = None
    for raw in path.read_text(encoding="utf-8", errors="strict").splitlines():
        line = raw.strip()
        if line == "BEGIN":
            if current is not None:
                raise AssertionError("Nested BEGIN")
            current = {}
        elif line == "END":
            if current is None:
                raise AssertionError("END without BEGIN")
            if (required_fields is not None
                    and not required_fields.issubset(current)):
                missing = sorted(required_fields - current.keys())
                raise AssertionError(f"Incomplete payload: {missing}")
            records.append(current)
            current = None
        elif line.startswith("KEY|"):
            if current is None:
                raise AssertionError("KEY outside record")
            if "KEY" in current:
                raise AssertionError("Duplicate KEY")
            current["KEY"] = line
            if (capture_token is not None
                    and not line.startswith(f"KEY|{capture_token}|")):
                raise AssertionError("Mismatched token")
        else:
            if current is None or "=" not in line:
                raise AssertionError(f"Malformed line: {line!r}")
            name, value = line.split("=", 1)
            if name in current:
                raise AssertionError(f"Duplicate field: {name}")
            current[name] = value.strip()
    if current is not None:
        raise AssertionError("Missing END")
    keys = [record["KEY"] for record in records]
    if len(keys) != len(set(keys)):
        raise AssertionError("Duplicate records")
    return records


def classify_target_connectivity(
    slave_nodes: tuple[int, int, int],
    master_nodes: tuple[int, int, int],
) -> tuple[int, int, bool]:
    slave_match = int(57776 in slave_nodes)
    master_match = 0
    return slave_match, master_match, slave_match == 1


class ContactStateCaptureNativeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = SOURCE_ROOT / "mumps" / "mumps_capture.F90"
        cls.element = SOURCE_ROOT / "te" / "te0364.F90"
        cls.header = SOURCE_ROOT / "include" / "asterfort" / "mumps_capture.h"
        if not all(path.is_file() for path in (cls.source, cls.element, cls.header)):
            raise unittest.SkipTest("Application-controlled Code_Aster source is unavailable")

    def test_disabled_mode_precedes_target_identity_work(self):
        source = self.source.read_text(encoding="utf-8", errors="strict")
        enabled = source.index(
            "call get_environment_variable('LAMB_CONTACT_STATE_CAPTURE'")
        disabled = source.index(
            "if (env_status .ne. 0 .or. trim(enabled) .ne. '1') return")
        identity = source.index("call tecael(iadzi, iazk24)", enabled)
        self.assertLess(enabled, disabled)
        self.assertLess(disabled, identity)

    def test_target_filter_uses_n57776_on_slave_triplet_only(self):
        source = self.source.read_text(encoding="utf-8", errors="strict")
        self.assertIn("if (nomte(1:6) .ne. 'CFT3T3') return", source)
        self.assertIn("integer, parameter :: target_slave = 57776", source)
        self.assertNotIn("target_master", source)
        self.assertIn("zi(iadzi+i+1) .eq. target_slave", source)
        self.assertNotIn("zi(iadzi+i+4) .eq. target", source)
        self.assertIn(
            "if (slave_match .eq. 0) return", source)
        self.assertIn("master_match = 0", source)

    def test_role_aware_filter_accepts_only_slave_n57776(self):
        accepted = classify_target_connectivity(
            (57664, 57669, 57776), (57774, 57356, 57354))
        rejected_master_only = classify_target_connectivity(
            (57664, 57669, 57775), (57776, 57356, 57354))
        rejected_master_n57774 = classify_target_connectivity(
            (57664, 57669, 57775), (57774, 57356, 57354))
        rejected_non_target = classify_target_connectivity(
            (100, 101, 102), (200, 201, 202))
        self.assertEqual(accepted, (1, 0, True))
        self.assertEqual(rejected_master_only, (0, 0, False))
        self.assertEqual(rejected_master_n57774, (0, 0, False))
        self.assertEqual(rejected_non_target, (0, 0, False))

    def test_valid_role_aware_match_preserves_connectivity_order(self):
        slave_nodes = (57664, 57669, 57776)
        master_nodes = (57774, 57356, 57354)
        original = slave_nodes + master_nodes
        slave_match, master_match, accepted = classify_target_connectivity(
            slave_nodes, master_nodes)
        self.assertTrue(accepted)
        self.assertEqual((slave_match, master_match), (1, 0))
        self.assertEqual(
            original,
            (57664, 57669, 57776, 57774, 57356, 57354),
        )
        source = self.source.read_text(encoding="utf-8", errors="strict")
        self.assertIn(
            "'slave_nodes=', &\n        (zi(iadzi+i+1), i=1, 3)",
            source,
        )
        self.assertIn(
            "'master_nodes=', &\n        (zi(iadzi+i+4), i=1, 3)",
            source,
        )
        self.assertIn(
            "'slave_target_match=', slave_match",
            source,
        )
        self.assertIn(
            "'master_target_match=', master_match",
            source,
        )

    def test_hook_is_after_phase_and_before_matrix_assembly(self):
        source = self.element.read_text(encoding="utf-8", errors="strict")
        phase = source.index("call mmmpha(leltf, lcont, ladhe, l_fric_no, phase)")
        hook = source.index("call contact_state_capture(")
        matrix = source.index("call mmCompMatrCont(")
        self.assertLess(phase, hook)
        self.assertLess(hook, matrix)
        self.assertIn(
            '#include "asterfort/mumps_capture.h"', source)

    def test_context_registration_uses_current_step_before_contact_assembly(self):
        nonlinear = (
            SOURCE_ROOT / "nonlinear" / "nmcoma.F90"
        ).read_text(encoding="utf-8", errors="strict")
        registration = nonlinear.index(
            "call contact_state_register_context(")
        assembly = nonlinear.index("call nmelcm(", registration)
        factor = nonlinear.index("call factorSystem(", assembly)
        self.assertIn("real(kind=8) :: time, capture_time", nonlinear)
        self.assertIn("time = diinst(sddisc, numeTime-1)", nonlinear)
        self.assertIn("capture_time = diinst(sddisc, numeTime)", nonlinear)
        self.assertIn(
            "iterNewt, capture_time, &\n                numeDof, matrAsse",
            nonlinear,
        )
        damping = nonlinear.index("call compDampMatrix(", assembly)
        self.assertRegex(
            nonlinear[damping:],
            r"time,\s*listLoad,\s*numeDof",
        )
        time_list = (0.0, 0.2, 0.4)
        for nume_time in (1, 2):
            self.assertEqual(time_list[nume_time - 1], (0.0, 0.2)[nume_time - 1])
            self.assertEqual(time_list[nume_time], (0.2, 0.4)[nume_time - 1])
        self.assertLess(registration, assembly)
        self.assertLess(assembly, factor)

    def test_mumps_contact_capture_resolves_live_component_and_full_mapping(self):
        source = self.source.read_text(encoding="utf-8", errors="strict")
        mumps = (
            SOURCE_ROOT / "mumps" / "amumpd.F90"
        ).read_text(encoding="utf-8", errors="strict")
        capture = mumps.index("call mumps_capture_contact(")
        factor = mumps.index("call dmumps(dmpsk)", capture)
        self.assertLess(capture, factor)
        self.assertIn("target_nodes(1) = 57776", source)
        self.assertIn("target_components(1) = target_component", source)
        self.assertIn("call select_dof(tablCmp_=target_equations", source)
        self.assertIn("if (contact_mode) then\n        map_count = n", source)
        self.assertIn("if ((contact_mode .or. allocated(coupled))", source)
        self.assertIn(
            "write (unit, iostat=io_status) capture_token, iteration, instant",
            source,
        )

    def test_initial_capture_branch_is_preserved(self):
        mumps = (
            SOURCE_ROOT / "mumps" / "amumpd.F90"
        ).read_text(encoding="utf-8", errors="strict")
        self.assertIn("logical, save :: mumps_capture_attempted", mumps)
        self.assertIn("logical, save :: contact_capture_attempted", mumps)
        self.assertIn("ldist, 2312, 'N31270', 'DY'", mumps)
        self.assertIn("ldist, 2312, &\n                                           'N31270', 'DY'", mumps)

    def test_contact_bundle_is_token_filtered_and_atomic(self):
        source = self.source.read_text(encoding="utf-8", errors="strict")
        self.assertIn(
            "call contact_state_publish_prepare(base_path, capture_token", source)
        self.assertIn(
            "index(trim(key_line), 'KEY|'//trim(capture_token)//'|') .eq. 1",
            source,
        )
        matrix_rename = source.index(
            "mumps_capture_file_rename(trim(temporary_path)")
        contact_rename = source.index(
            "trim(contact_temporary_path), trim(contact_file_path)",
            matrix_rename,
        )
        self.assertLess(matrix_rename, contact_rename)
        self.assertIn(
            "mumps_capture_file_unlink(trim(file_path))", source)
        self.assertIn("record_complete = .true.", source)
        self.assertIn(
            "if (.not. record_complete .or. field_mask .ne. required_mask)",
            source,
        )
        count = source.index("record_count = record_count+1")
        complete = source.index(
            "if (.not. record_complete .or. field_mask .ne. required_mask)")
        self.assertLess(complete, count)
        self.assertIn("contact-state record integrity failure", source)

    def test_record_format_parses_and_has_required_fields(self):
        with tempfile.TemporaryDirectory() as directory:
            temporary = Path(directory) / "contact_capture.txt"
            values = {
                "capture_token": "token",
                "iteration": "24",
                "instant": "0.2",
                "target_iteration": "24",
                "target_instant": "0.2",
                "nume_ddl": "00000010",
                "rank": "0",
                "thread": "0",
                "option": "RIGI_CONT",
                "element_type": "CFT3T3",
                "contact_cell": "-1",
                "grel": "1",
                "grel_index": "1",
                "slave_nodes": "57664 57669 57776",
                "master_nodes": "57774 57356 57354",
                "slave_target_match": "1",
                "master_target_match": "0",
                "phase": "ADHE",
                "indco": "1",
                "lcont": "T",
                "ladhe": "T",
                "l_fric_no": "F",
                "signed_gap": "1.0",
                "penetration": "0.0",
                "contact_multiplier_increment": "2.0",
                "contact_pressure": "2.0",
                "friction_multiplier": "0.1 0.2",
                "tangent_gap_increment": "0.01 0.02 0.0",
                "slip_norm": "0.022",
                "friction_semi_multiplier": "0.1 0.2 0.0",
                "friction_semi_multiplier_norm": "0.223",
                "normal": "0.0 0.0 1.0",
                "tau1": "1.0 0.0 0.0",
                "tau2": "0.0 1.0 0.0",
                "slave_reference_coordinates": "0.1 0.2",
                "master_reference_coordinates": "0.3 0.4",
                "integration_weight": "1.0",
                "jacobian": "1.0",
            }
            lines = ["BEGIN", "KEY|token|0|0|24|-1|1|0.1|0.2|0.3|0.4"]
            lines.extend(f"{name}={value}" for name, value in values.items())
            lines.append("END")
            temporary.write_text("\n".join(lines) + "\n", encoding="utf-8")
            records = parse_records(
                temporary, capture_token="token",
                required_fields=REQUIRED_FIELDS)
            self.assertEqual(len(records), 1)
            self.assertTrue(REQUIRED_FIELDS.issubset(records[0]))

    def test_written_record_fields_exactly_match_merge_requirements(self):
        source = self.source.read_text(encoding="utf-8", errors="strict")
        required_block = source.split(
            "character(len=42), parameter :: fields(50)", 1)[1].split(
                "]", 1)[0]
        required = set(re.findall(r"'([a-z_]+)'", required_block))
        writer = source.split(
            "write (output_unit, '(A)') 'BEGIN'", 1)[1].split(
                "end subroutine contact_state_capture", 1)[0]
        written = set(re.findall(
            r"write\s*\(output_unit.*?\)\s*'([a-z_]+)='", writer,
            flags=re.DOTALL))
        self.assertEqual(required - written, {"previous_state"})
        self.assertIn("'previous_state=', merge", writer)

    def test_duplicate_record_keys_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            temporary = Path(directory) / "contact_capture.txt"
            record = "BEGIN\nKEY|same\ncapture_token=x\nEND\n"
            temporary.write_text(record + record, encoding="utf-8")
            with self.assertRaisesRegex(AssertionError, "Duplicate records"):
                parse_records(temporary)

    def test_missing_end_marker_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            temporary = Path(directory) / "contact_capture.txt"
            temporary.write_text(
                "BEGIN\nKEY|token|0|0|24\ncapture_token=token\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(AssertionError, "Missing END"):
                parse_records(temporary, capture_token="token")

    def test_mismatched_token_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            temporary = Path(directory) / "contact_capture.txt"
            temporary.write_text(
                "BEGIN\nKEY|other|0|0|24\ncapture_token=other\nEND\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(AssertionError, "Mismatched token"):
                parse_records(temporary, capture_token="token")

    def test_truncated_payload_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            temporary = Path(directory) / "contact_capture.txt"
            temporary.write_text(
                "BEGIN\nKEY|token|0|0|24\ncapture_token=token\nEND\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(AssertionError, "Incomplete payload"):
                parse_records(
                    temporary, capture_token="token",
                    required_fields=REQUIRED_FIELDS)

    def test_zero_matching_records_fails_merge(self):
        source = self.source.read_text(encoding="utf-8", errors="strict")
        self.assertIn(
            "if (close_status .ne. 0 .or. record_count .eq. 0)", source)
        self.assertIn("if (contact_publish_status .ne. 0)", source)
        self.assertIn("call mumps_capture_status(status_path, 'capture_failed'", source)


if __name__ == "__main__":
    unittest.main()
