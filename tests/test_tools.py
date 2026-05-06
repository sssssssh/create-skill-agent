from create_skill_agent.tools import (
    ApproveArgs,
    AskQuestionArgs,
    FileEntry,
    FinalizeIntentArgs,
    ProduceSkillFilesArgs,
    RequestRevisionArgs,
)


def test_file_entry_roundtrip():
    fe = FileEntry(path="SKILL.md", content="hello")
    assert fe.path == "SKILL.md"
    assert fe.content == "hello"


def test_finalize_intent_args_accepts_dict():
    args = FinalizeIntentArgs(
        intent={
            "name": "test-skill",
            "description": "desc",
            "triggers": ["t1"],
            "inputs": "in",
            "outputs": "out",
            "edge_cases": [],
            "dependencies": [],
            "needs_scripts": False,
            "needs_references": False,
            "needs_assets": False,
        }
    )
    assert args.intent["name"] == "test-skill"


def test_produce_skill_files_args():
    args = ProduceSkillFilesArgs(files=[FileEntry(path="SKILL.md", content="x")])
    assert len(args.files) == 1
    assert args.files[0].path == "SKILL.md"


def test_ask_question_args():
    assert AskQuestionArgs(text="What is X?").text == "What is X?"


def test_approve_args_is_empty():
    assert ApproveArgs().model_dump() == {}


def test_request_revision_args():
    assert RequestRevisionArgs(notes="too vague").notes == "too vague"
