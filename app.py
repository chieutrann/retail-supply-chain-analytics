import struct
import urllib.parse
from itertools import chain, repeat
import pandas as pd
import sqlalchemy as sa
from azure.identity import InteractiveBrowserCredential, DefaultAzureCredential

class FabricLakehouseConnector:
    """
    A reusable connector for querying Microsoft Fabric Lakehouse SQL Analytics Endpoints
    using Entra ID (Azure AD) authentication.
    """
    def __init__(self, sql_endpoint: str, database: str, use_interactive_login: bool = True):
        """
        Initialize the connector.
        
        Args:
            sql_endpoint (str): The SQL connection string endpoint (e.g., 'xxxxxxx.datawarehouse.fabric.microsoft.com')
            database (str): The name of your Lakehouse/database
            use_interactive_login (bool): If True, opens a browser to log in. If False, uses DefaultAzureCredential.
        """
        self.sql_endpoint = sql_endpoint
        self.database = database
        self.credential = InteractiveBrowserCredential() if use_interactive_login else DefaultAzureCredential()
        self.engine = None
        
    def _get_token_bytes(self) -> bytes:
        """Fetches the Entra ID token and packs it into the Windows byte string format required by pyodbc."""
        token_object = self.credential.get_token("https://database.windows.net//.default")
        token_as_bytes = bytes(token_object.token, "UTF-8")
        encoded_bytes = bytes(chain.from_iterable(zip(token_as_bytes, repeat(0))))
        return struct.pack("<i", len(encoded_bytes)) + encoded_bytes

    def connect(self):
        """Establishes the SQLAlchemy engine using the Entra ID token."""
        token_bytes = self._get_token_bytes()
        attrs_before = {1256: token_bytes}  # 1256 = SQL_COPT_SS_ACCESS_TOKEN

        conn_str = (
            f"Driver={{ODBC Driver 18 for SQL Server}};"
            f"Server={self.sql_endpoint},1433;"
            f"Database={self.database};"
            f"Encrypt=Yes;"
            f"TrustServerCertificate=No;"
        )
        params = urllib.parse.quote(conn_str)

        self.engine = sa.create_engine(
            f"mssql+pyodbc:///?odbc_connect={params}", 
            connect_args={'attrs_before': attrs_before}
        )
        print(f"Successfully connected to {self.database} at {self.sql_endpoint}")

    def query_to_dataframe(self, query: str) -> pd.DataFrame:
        """
        Executes a SQL query and returns the results as a Pandas DataFrame.
        
        Args:
            query (str): The SQL SELECT statement to execute.
            
        Returns:
            pd.DataFrame: The query results.
        """
        if self.engine is None:
            self.connect()
            
        return pd.read_sql(query, self.engine)

