from app.cases import CASES
from app.features import pack_features
from app.gemma.evidence import VOCAB, joint_token_ids
from app.gemma.plain import forward_tokens
from app.gemma.train import load_joint_gemma
from app.oracle import class_index, decide
from app.config import CLASS_NAMES


def test_joint_token_length():
    case = CASES["horizon-balloon"]
    ids = joint_token_ids(case.fallback_facts(), case.query)
    assert len(ids) == 24
    assert all(0 <= i < len(VOCAB) for i in ids)


def test_plaintext_joint_gemma_matches_oracle():
    model = load_joint_gemma()
    for case in CASES.values():
        logits = forward_tokens(model, joint_token_ids(case.fallback_facts(), case.query))
        pack = pack_features(case.fallback_facts(), case.query)
        assert CLASS_NAMES[int(logits.argmax())] == decide(pack)
        assert class_index(decide(pack)) == int(logits.argmax())
