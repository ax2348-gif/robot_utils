"""RowsDecoder (common/protocol.py) with its cached record dtype: the same rows, field for field, as the original
``np.rec.fromarrays`` decoding (names, dtype, values incl. NaN, shape, writability, attribute access)."""
import numpy as np
import pytest

from robot_utils.nodes.common.protocol import RowsDecoder


def reference(header, payload, fields):
    a = np.frombuffer(payload, header.get("dtype", "<f8")).reshape(-1, len(fields))
    return np.rec.fromarrays(a.T, names=list(fields))


@pytest.mark.parametrize("width,n", [(1, 1), (23, 1), (80, 3), (152, 1), (152, 7), (5, 0)])
def test_rows_records_decode_as_before(width, n):
    fields = [f"c{i}" for i in range(width)]
    dec = RowsDecoder()
    assert dec.decode({"type": "schema", "schema": 3, "fields": fields}, b"") is None
    rng = np.random.default_rng(width + n)
    for _ in range(3):                                   # the cached dtype reused
        rows = rng.normal(size=(n, width))
        if n:
            rows[0, 0] = np.nan
            rows[-1, -1] = np.inf
        h = {"type": "rows", "schema": 3, "n": n}
        got, ref = dec.decode(h, rows.tobytes()), reference(h, rows.tobytes(), fields)
        assert type(got) is type(ref) is np.recarray
        assert got.dtype == ref.dtype and got.dtype.names == ref.dtype.names and got.shape == ref.shape
        assert got.tobytes() == ref.tobytes()           # bit for bit (NaN, inf included)
        for f in fields:
            np.testing.assert_array_equal(got[f], ref[f])
        if n:
            assert np.array_equal(got.c0, ref.c0, equal_nan=True)     # attribute access (NaN kept)
            assert got[-1].item() == ref[-1].item() or n == 1    # NaN != NaN in a tuple compare
            assert np.array_equal(np.array(got[-1].item()), np.array(ref[-1].item()), equal_nan=True)
        assert got.flags.writeable                       # as fromarrays' copy: callers may write
        if n:
            got[f"c{width - 1}"][0] = 1.5
            assert got[0][f"c{width - 1}"] == 1.5


def test_inline_fields_and_dtype_and_memoryview_payload():
    dec = RowsDecoder()
    fields = ["t", "ax", "ay"]
    rows = np.arange(6, dtype=">f8").reshape(2, 3)
    h = {"type": "imu", "fields": fields, "dtype": ">f8"}
    got, ref = dec.decode(h, memoryview(rows.tobytes())), reference(h, rows.tobytes(), fields)
    assert got.dtype == ref.dtype and got.tobytes() == ref.tobytes()
    assert list(got.ay) == [2.0, 5.0]


def test_payload_not_whole_rows_is_refused():
    dec = RowsDecoder()
    dec.decode({"type": "schema", "schema": 1, "fields": ["a", "b"]}, b"")
    with pytest.raises(ValueError):
        dec.decode({"type": "rows", "schema": 1}, np.zeros(3).tobytes())


def test_unknown_schema_and_non_rows():
    dec = RowsDecoder()
    with pytest.raises(ValueError):
        dec.decode({"type": "rows", "schema": 9}, b"")
    assert dec.decode({"type": "ping"}, b"") is None


def test_wbc_stream_row_dict_is_the_per_field_dict():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    from quest_teleop.wbc_client import row_dict
    from robot_utils.nodes.wbc.node import stream_fields
    fields = stream_fields(["arm_left", "arm_right"], {"arm_left": 7, "arm_right": 7})[0]
    dec = RowsDecoder()
    dec.decode({"type": "schema", "schema": 1, "fields": fields}, b"")
    rows = np.random.default_rng(0).normal(size=(3, len(fields)))
    rows[2, 5] = np.nan
    r = dec.decode({"type": "rows", "schema": 1}, rows.tobytes())
    old = {name: float(r[-1][name]) for name in r.dtype.names}
    new = row_dict(r)
    assert list(new) == list(old) and all(type(v) is float for v in new.values())
    assert all(new[k] == old[k] or (new[k] != new[k] and old[k] != old[k]) for k in old)
