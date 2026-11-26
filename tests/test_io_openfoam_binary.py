"""OpenFOAM `format binary;` fields read the same as their ASCII twins.

Checked once against real data on 2026-11-25: a Cao A = 0 150x150x75 snapshot
read binary agreed with OpenFOAM's own foamFormatConvert ASCII output to the
six significant figures ASCII is written with.  These tests pin the layout
on synthetic files so the reader cannot drift.
"""
import numpy as np
import pytest

from rtfractal.io.openfoam import read_scalar_field, read_vector_field

HEADER = (b'FoamFile\n{\n    format      %s;\n    class       %s;\n%s'
          b'    object      f;\n}\n\ndimensions      [0 1 -1 0 0 0 0];\n\n')


def _write(path, fmt, cls, kind, vals, arch=b''):
    with open(path, 'wb') as fh:
        fh.write(HEADER % (fmt, cls, arch))
        n = len(vals)
        fh.write(b'internalField   nonuniform List<%s> \n%d\n(' % (kind, n))
        if fmt == b'binary':
            fh.write(np.ascontiguousarray(vals, dtype='<f8').tobytes())
        else:
            fh.write(b'\n')
            for v in vals:
                if np.ndim(v):
                    fh.write(b'(%s)\n' % b' '.join(b'%.17g' % x for x in v))
                else:
                    fh.write(b'%.17g\n' % v)
        fh.write(b')\n;\n\nboundaryField\n{\n}\n')


def test_scalar_binary_matches_ascii(tmp_path):
    vals = np.random.default_rng(1).random(1001)
    _write(tmp_path / 'b', b'binary', b'volScalarField', b'scalar', vals)
    _write(tmp_path / 'a', b'ascii', b'volScalarField', b'scalar', vals)
    np.testing.assert_array_equal(read_scalar_field(tmp_path / 'b', 1001), vals)
    np.testing.assert_array_equal(read_scalar_field(tmp_path / 'a', 1001), vals)


def test_vector_binary_matches_ascii(tmp_path):
    vals = np.random.default_rng(2).normal(size=(777, 3))
    _write(tmp_path / 'b', b'binary', b'volVectorField', b'vector', vals)
    _write(tmp_path / 'a', b'ascii', b'volVectorField', b'vector', vals)
    np.testing.assert_array_equal(read_vector_field(tmp_path / 'b', 777), vals)
    np.testing.assert_array_equal(read_vector_field(tmp_path / 'a', 777), vals)


def test_binary_count_mismatch_raises(tmp_path):
    _write(tmp_path / 'b', b'binary', b'volScalarField', b'scalar', np.zeros(10))
    with pytest.raises(ValueError):
        read_scalar_field(tmp_path / 'b', 11)


def test_binary_non_default_arch_refused(tmp_path):
    arch = b'    arch        "LSB;label=32;scalar=32";\n'
    _write(tmp_path / 'b', b'binary', b'volScalarField', b'scalar', np.zeros(4), arch)
    with pytest.raises(NotImplementedError):
        read_scalar_field(tmp_path / 'b', 4)
