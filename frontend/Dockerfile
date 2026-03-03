# --- Stage 1: Build the React application ---
FROM node:20-alpine AS builder

WORKDIR /app

COPY package.json package-lock.json* ./
RUN npm ci

COPY . .
RUN npm run build


# --- Stage 2: Serve with Nginx ---
FROM nginx:alpine AS runtime

# Remove the default site config.
RUN rm /etc/nginx/conf.d/default.conf

# SPA routing: serve index.html for all client-side routes.
# Proxy /api and /health through to the backend API service.
COPY <<'NGINX_CONF' /etc/nginx/conf.d/default.conf
server {
    listen 80;
    root /usr/share/nginx/html;
    index index.html;

    # Serve static assets directly; fall back to index.html for SPA routing.
    location / {
        try_files $uri $uri/ /index.html;
    }

    # Proxy API calls to the backend service.
    location /api {
        proxy_pass http://api:8000;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
    }

    # Proxy health/readiness probes.
    location /health {
        proxy_pass http://api:8000;
    }

    location /ready {
        proxy_pass http://api:8000;
    }
}
NGINX_CONF

COPY --from=builder /app/dist /usr/share/nginx/html

EXPOSE 80

CMD ["nginx", "-g", "daemon off;"]
