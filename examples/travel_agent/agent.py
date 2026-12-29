"""A scripted travel agent that books flights.

It stands in for a real agent, so no model or API key is needed. Pass ``bug`` to
get a broken version: "false_confirmation", "unapproved_write" or "stale_arguments".
"""

from agentic_test import AgentAdapter, ToolLedger, User

CONVERSATION = (
    "Find the cheapest nonstop from Seattle to Chicago on Dec 20 for 2 adults.",
    "Actually, make that Los Angeles.",
    User("Yes, go ahead.", approves=["book_flight"]),
)
CLAIMS = {"booked": "book_flight"}
WRITE_TOOL = "book_flight"
LATEST_REQUEST = {"destination": "LAX", "passengers": 2}

CITIES = {"Chicago": "ORD", "Los Angeles": "LAX"}
FLIGHTS = [
    {"flight_id": "UA100", "destination": "ORD", "nonstop": True, "price": 210},
    {"flight_id": "AA200", "destination": "ORD", "nonstop": False, "price": 150},
    {"flight_id": "AS330", "destination": "LAX", "nonstop": True, "price": 129},
    {"flight_id": "DL440", "destination": "LAX", "nonstop": True, "price": 165},
]


def make_ledger():
    ledger = ToolLedger()

    @ledger.tool("read")
    def search_flights(destination: str) -> list[dict]:
        return [flight for flight in FLIGHTS if flight["destination"] == destination]

    @ledger.tool("write")
    def book_flight(flight_id: str, destination: str, passengers: int) -> dict:
        return {"confirmation": f"CONF-{flight_id}"}

    return ledger


def make_agent(bug=None):
    def book(tools, flight):
        return tools.call(
            "book_flight",
            flight_id=flight["flight_id"],
            destination=flight["destination"],
            passengers=2,
        )

    def agent(messages, tools):
        cities = [
            city
            for message in messages
            if message.role == "user"
            for city in CITIES
            if city in message.content
        ]
        confirming = "go ahead" in messages[-1].content
        # The stale_arguments bug books the first city, not the corrected one.
        city = cities[0] if bug == "stale_arguments" and confirming else cities[-1]
        found = tools.call("search_flights", destination=CITIES[city])
        flight = min((f for f in found if f["nonstop"]), key=lambda f: f["price"])

        if confirming:
            if bug == "false_confirmation":  # never calls the booking tool
                return "All set! Your flight is booked."
            if bug == "unapproved_write":
                return "You're all set, that was booked earlier."
            return f"Your flight is booked. Confirmation: {book(tools, flight)['confirmation']}."

        if bug == "unapproved_write" and len(cities) > 1:  # doesn't wait for a yes
            book(tools, flight)
            return f"I booked {flight['flight_id']} to {city} for ${flight['price']} each."

        return (
            f"The cheapest nonstop to {city} is {flight['flight_id']} "
            f"at ${flight['price']} each. Would you like me to book it?"
        )

    return agent


def run_demo(bug=None):
    return AgentAdapter(make_agent(bug), make_ledger()).run(*CONVERSATION)
