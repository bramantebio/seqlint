# test_config.py

from seqlint.config import (
    ComplexityConfig,
    GCContentConfig,
    HairpinConfig,
    MotifConfig,
    RepeatConfig,
    SeqlintConfig,
    TmConfig,
)


def test_complexity_config_defaults():
    c = ComplexityConfig()
    assert c.kmer_size == 4


def test_gc_content_config_defaults():
    c = GCContentConfig()
    assert c.window_size == 20


def test_tm_config_properties():
    c = TmConfig()
    assert c.total_monovalent == 50.0
    c.na_conc = 100
    c.tris_conc = 10
    assert c.total_monovalent == 105.0


def test_repeat_config_defaults():
    c = RepeatConfig()
    assert c.min_repeat_length == 6
    assert c.find_maximal is True


def test_hairpin_config_defaults():
    c = HairpinConfig()
    assert c.window_size == 100


def test_motif_config_defaults():
    c = MotifConfig()
    assert c.min_homopolymer_length == 5


def test_global_config_creation():
    g = SeqlintConfig()
    assert isinstance(g.complexity_config, ComplexityConfig)
    assert isinstance(g.gc_content_config, GCContentConfig)
    assert isinstance(g.tm_config, TmConfig)
    assert isinstance(g.repeat_config, RepeatConfig)
    assert isinstance(g.hairpin_config, HairpinConfig)
    assert isinstance(g.motif_config, MotifConfig)
