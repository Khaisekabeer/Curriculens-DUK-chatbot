import requests


class SECClient:

    BASE_URL = "https://data.sec.gov"

    def __init__(self, user_agent: str):

        self.session = requests.Session()

        self.session.headers.update({
            "User-Agent": user_agent,
            "Accept-Encoding": "gzip, deflate",
            "Host": "data.sec.gov"
        })

    def get_company_submissions(self, cik: str):

        cik = cik.zfill(10)

        url = f"{self.BASE_URL}/submissions/CIK{cik}.json"

        response = self.session.get(
            url,
            timeout=30
        )

        response.raise_for_status()

        return response.json()