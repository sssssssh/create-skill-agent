from create_skill_agent.graph import build_graph


def test_build_graph_smoke(fake_model_factory):
    model = fake_model_factory([])
    g = build_graph(model=model)
    assert g is not None
    assert hasattr(g, "invoke")
    assert hasattr(g, "ainvoke")
