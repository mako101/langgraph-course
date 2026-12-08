import json
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import urlopen

from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langchain_tavily import TavilySearch

load_dotenv()


@tool
def convert_currency(from_currency: str, to_currency: str, amount: float = 1) -> dict:
    """Convert money from one currency to another using the latest European Central Bank rate.

    Args:
        from_currency: ISO 4217 code to convert from, such as USD.
        to_currency: ISO 4217 code to convert to, such as EUR.
        amount: Amount of from_currency to convert. Defaults to 1.
    """
    source = from_currency.strip().upper()
    target = to_currency.strip().upper()
    query = urlencode({"amount": amount, "from": source, "to": target})
    url = f"https://api.frankfurter.app/latest?{query}"
    try:
        with urlopen(url, timeout=15) as response:
            data = json.load(response)
    except HTTPError as exc:
        return f"Currency conversion failed ({exc.code}). Use 3-letter codes such as USD and EUR."
    except URLError as exc:
        return f"Currency conversion failed: {exc.reason}"
    converted = data["rates"][target]
    print(f"{data['amount']} {data['base']} = {converted} {target} on {data['date']}")
    return {
        "from": {"currency": data["base"], "amount": data["amount"]},
        "to": {"currency": target, "amount": converted},
        "date": data["date"],
    }


# avaiable tools list
tools = [TavilySearch(max_results=1), convert_currency]

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0).bind_tools(tools)
