def test_chain_world_builds(chain_world):
    assert chain_world.services["frontend"].deps == ["checkout"]
    assert chain_world.services["payments"].deps == []
