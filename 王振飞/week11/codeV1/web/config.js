// HTML可独立部署。不同端口本地运行时连接Python API；同源部署无需设置。
export const API_BASE = location.port === '5173' ? `${location.protocol}//${location.hostname}:3001` : '';
