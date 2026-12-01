from fastapi.testclient import TestClient
from backend.main import app
from backend.decision import make_decision

# Create a test client
client = TestClient(app)

# Test home endpoint
def test_home():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["status"] == "running"

# Test health endpoint
def test_health():
    response = client.get("/health")
    assert response.status_code == 200

# Test low-risk transactions
def test_approve():
    assert make_decision(0.15) == "APPROVE"

# Test medium-risk transactions
def test_verify():
    assert make_decision(0.65) == "VERIFY"

# Test high-risk transactions
def test_deny():
    assert make_decision(0.95) == "DENY"

# Test the approval boundary
def test_approve_boundary():
    assert make_decision(0.39) == "APPROVE"

# Test the verification boundary
def test_verify_boundary():
    assert make_decision(0.40) == "VERIFY"

# Test the upper verification boundary
def test_upper_verify_boundary():
    assert make_decision(0.79) == "VERIFY"

# Test the denial boundary
def test_deny_boundary():
    assert make_decision(0.80) == "DENY"