from http.server import HTTPServer
from socketserver import TCPServer

class LoopbackServer(HTTPServer):
    """Windows 내장 Python의 한글 호스트명 역방향 조회 없이 로컬 단말에 바인딩한다."""
    def server_bind(self):
        if self.server_address[0]!='127.0.0.1':raise ValueError('로컬 주소만 사용할 수 있습니다.')
        TCPServer.server_bind(self)
        self.server_name,self.server_port=self.server_address[:2]
