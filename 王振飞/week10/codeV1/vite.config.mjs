import { defineConfig, loadEnv } from 'vite';

export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, process.cwd(), '');
  return {
    server: {
      proxy: {
        '/api': {
          target: `http://127.0.0.1:${env.PORT || 3001}`,
          // Vite 的字符串简写会设置 changeOrigin: true，改写 Host，
          // 导致浏览器 Origin(:5173) 与后端收到的 Host(:3001) 不一致。
          // 保留原始 Host，使后端的同源检查适用于实际浏览器请求。
          changeOrigin: false,
        },
      },
    },
  };
});
