import asyncio
import json

from fastapi.testclient import TestClient

from bankmate.api import create_app
from bankmate.mcp_server import create_server
from tests.fakes import tool_call

IBAN = "TR330006100519786457841326"


def test_api_chat_and_approval_flow(make_assistant, session_factory):
    assistant, _ = make_assistant([
        "account",
        tool_call("prepare_transfer", {"to_iban": "[IBAN_1]", "recipient_name": "Ayşe Demir", "amount": 250}),
    ])
    with TestClient(create_app(assistant, session_factory)) as client:
        assert client.get("/health").json() == {"status": "ok"}
        assert "BankMate" in client.get("/").text
        assert len(client.get("/api/customers").json()) == 3
        before = client.get("/api/customers/1/accounts").json()[0]["balance"]

        r = client.post("/api/chat", json={"customer_id": 1, "session_id": "web1",
                                           "message": f"{IBAN} Ayşe Demir 250 TL gönder"}).json()
        assert r["approval"]["transfer"]["amount"] == 250
        assert IBAN not in json.dumps(r)

        r = client.post("/api/chat/decision", json={"customer_id": 1, "session_id": "web1", "approve": True}).json()
        assert "gönderildi" in r["reply"]
        assert client.get("/api/customers/1/accounts").json()[0]["balance"] == before - 250


def test_api_rejects_unknown_customer(make_assistant, session_factory):
    assistant, _ = make_assistant([])
    with TestClient(create_app(assistant, session_factory)) as client:
        assert client.post("/api/chat", json={"customer_id": 999, "message": "hi"}).status_code == 404


def test_mcp_server_tools(session_factory, retriever):
    server = create_server(session_factory, customer_id=1, retriever=retriever)

    async def run():
        tools = {t.name: t for t in await server.list_tools()}
        assert {"list_accounts", "prepare_transfer", "confirm_transfer", "search_bank_docs"} <= tools.keys()
        assert tools["confirm_transfer"].annotations.destructive_hint is True
        assert tools["list_accounts"].annotations.read_only_hint is True
        # No tool lets the client pick a customer.
        assert all("customer_id" not in json.dumps(t.input_schema) for t in tools.values())

        staged = await server.call_tool("prepare_transfer",
                                        {"to_iban": IBAN, "recipient_name": "Ali", "amount": 10})
        transfer = json.loads(staged.content[0].text)
        assert transfer["status"] == "pending"
        done = await server.call_tool("confirm_transfer", {"transfer_id": transfer["transfer_id"], "approve": True})
        assert json.loads(done.content[0].text)["status"] == "completed"

        docs = await server.call_tool("search_bank_docs", {"query": "kartımı kaybettim"})
        assert "Kartımı kaybettim" in docs.content[0].text

    asyncio.run(run())
