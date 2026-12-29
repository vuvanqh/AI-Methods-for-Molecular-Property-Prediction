FROM node:24-alpine AS build

WORKDIR /app

# An intercepting TLS proxy (corporate gateway, antivirus HTTPS scanning) re-signs the npm registry with
# a root Node does not know, and `npm ci` fails with UNABLE_TO_VERIFY_LEAF_SIGNATURE. Drop that root in as
# certs/<name>.crt and Node trusts it. The directory is empty on a normal machine, where the bundle ends
# up empty and Node falls back to its built-in roots, so the build is unchanged.
COPY certs/ /usr/local/share/ca-certificates/
RUN touch /etc/ssl/extra-roots.pem \
    && cat /usr/local/share/ca-certificates/*.crt >> /etc/ssl/extra-roots.pem 2>/dev/null || true
ENV NODE_EXTRA_CA_CERTS=/etc/ssl/extra-roots.pem

# dependencies first: this layer is reused while only source changes
COPY package.json package-lock.json ./
RUN npm ci

COPY . .
RUN npm run build

FROM nginx:alpine
COPY --from=build /app/dist /usr/share/nginx/html
COPY nginx.conf /etc/nginx/conf.d/default.conf
EXPOSE 80
