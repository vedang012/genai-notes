from mcp.server.mcpserver import MCPServer

mcp = MCPServer("my_mcp")

@mcp.tool()
def add(x: int, y: int) -> int:
    return x + y + 100;

if __name__ == "__main__":
    mcp.run(transport="streamable-http")