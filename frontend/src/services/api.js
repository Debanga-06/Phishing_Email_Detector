const API_BASE_URL =
  process.env.NODE_ENV === 'production'
    ? 'https://phishing-email-detector-wiom.onrender.com'
    : process.env.REACT_APP_API_URL || 'http://localhost:8000';

class APIService {
  constructor() {
    this.token = localStorage.getItem('access_token');
    this.loading = new Set();
    this.cache = new Map();
    this.cacheExpiry = new Map();
  }

  // ===================== HEADERS =====================
  getHeaders() {
    const headers = {
      'Content-Type': 'application/json',
    };

    if (this.token) {
      headers.Authorization = `Bearer ${this.token}`;
    }

    return headers;
  }

  // ===================== TOKEN =====================
  setToken(token) {
    this.token = token;
    localStorage.setItem('access_token', token);
  }

  clearToken() {
    this.token = null;
    localStorage.removeItem('access_token');
    localStorage.removeItem('user');
    this.cache.clear();
    this.cacheExpiry.clear();
  }

  // ===================== LOADING STATE =====================
  setLoading(operation, isLoading) {
    if (isLoading) {
      this.loading.add(operation);
    } else {
      this.loading.delete(operation);
    }

    window.dispatchEvent(
      new CustomEvent('apiLoadingChange', {
        detail: {
          loading: this.loading.size > 0,
          operations: [...this.loading],
        },
      })
    );
  }

  isLoading(operation = null) {
    return operation ? this.loading.has(operation) : this.loading.size > 0;
  }

  // ===================== FETCH UTILS =====================
  async fetchWithTimeout(url, options, timeout = 30000) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeout);

    try {
      const response = await fetch(url, {
        ...options,
        signal: controller.signal,
      });
      clearTimeout(timer);
      return response;
    } catch (error) {
      clearTimeout(timer);
      if (error.name === 'AbortError') {
        throw new Error('Request timeout. Please check your connection.');
      }
      throw error;
    }
  }

  async makeRequestWithRetry(url, options, maxRetries = 3) {
    let lastError;

    for (let i = 0; i <= maxRetries; i += 1) {
      try {
        return await this.fetchWithTimeout(url, options);
      } catch (error) {
        lastError = error;

        if (
          error.status >= 400 &&
          error.status < 500 &&
          error.status !== 408 &&
          error.status !== 429
        ) {
          throw error;
        }

        if (i < maxRetries) {
          await new Promise((resolve) =>
            setTimeout(resolve, 2 ** i * 1000)
          );
        }
      }
    }

    throw lastError;
  }

  // ===================== RESPONSE HANDLING =====================
  async refreshTokenIfNeeded(response) {
    if (response.status === 401) {
      this.clearToken();
      window.location.href = '/login';
      throw new Error('Session expired. Please login again.');
    }
    return response;
  }

  async handleResponse(response) {
    await this.refreshTokenIfNeeded(response);

    if (!response.ok) {
      let message = `HTTP error! status: ${response.status}`;

      try {
        const error = await response.json();
        message = error.detail || error.message || message;
      } catch {
        // ignore
      }

      switch (response.status) {
        case 413:
          throw new Error('File too large. Maximum size is 50MB');
        case 429:
          throw new Error('Too many requests. Please wait and try again.');
        case 500:
          throw new Error('Server error. Please try again later.');
        default:
          throw new Error(message);
      }
    }

    return response.json();
  }

  // ===================== CACHE =====================
  async getCachedData(key, fetchFunction, cacheTime = 5 * 60 * 1000) {
    const now = Date.now();
    const expiry = this.cacheExpiry.get(key);

    if (this.cache.has(key) && expiry && now < expiry) {
      return this.cache.get(key);
    }

    const data = await fetchFunction();
    this.cache.set(key, data);
    this.cacheExpiry.set(key, now + cacheTime);
    return data;
  }

  clearCache() {
    this.cache.clear();
    this.cacheExpiry.clear();
  }

  // ===================== AUTH =====================
  async register(userData) {
    this.setLoading('register', true);
    try {
      const response = await this.makeRequestWithRetry(
        `${API_BASE_URL}/auth/register`,
        {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(userData),
        }
      );
      return this.handleResponse(response);
    } finally {
      this.setLoading('register', false);
    }
  }

  async login(credentials) {
    this.setLoading('login', true);
    try {
      const response = await this.makeRequestWithRetry(
        `${API_BASE_URL}/auth/login`,
        {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(credentials),
        }
      );

      const data = await this.handleResponse(response);
      this.setToken(data.access_token);
      return data;
    } finally {
      this.setLoading('login', false);
    }
  }

  // ===================== SCANNING =====================
  async scanEmail(emailData) {
    this.setLoading('scanEmail', true);
    try {
      const response = await this.makeRequestWithRetry(
        `${API_BASE_URL}/scan/email`,
        {
          method: 'POST',
          headers: this.getHeaders(),
          body: JSON.stringify(emailData),
        }
      );
      return this.handleResponse(response);
    } finally {
      this.setLoading('scanEmail', false);
    }
  }

  async scanFile(file) {
    this.setLoading('scanFile', true);
    try {
      const formData = new FormData();
      formData.append('file', file);

      const response = await this.makeRequestWithRetry(
        `${API_BASE_URL}/scan/file`,
        {
          method: 'POST',
          headers: {
            Authorization: `Bearer ${this.token}`,
          },
          body: formData,
        }
      );
      return this.handleResponse(response);
    } finally {
      this.setLoading('scanFile', false);
    }
  }

  async batchScanEmails(emails) {
    this.setLoading('batchScan', true);
    try {
      const response = await this.makeRequestWithRetry(
        `${API_BASE_URL}/scan/batch-email`,
        {
          method: 'POST',
          headers: this.getHeaders(),
          body: JSON.stringify(emails),
        }
      );
      return this.handleResponse(response);
    } finally {
      this.setLoading('batchScan', false);
    }
  }

  // ===================== HISTORY & STATS =====================
  async getScanHistory(limit = 50) {
    return this.getCachedData(
      `scanHistory_${limit}`,
      async () => {
        const response = await this.makeRequestWithRetry(
          `${API_BASE_URL}/scan/history?limit=${limit}`,
          {
            method: 'GET',
            headers: this.getHeaders(),
          }
        );
        return this.handleResponse(response);
      },
      2 * 60 * 1000
    );
  }

  async getDashboardStats() {
    return this.getCachedData('dashboardStats', async () => {
      const response = await this.makeRequestWithRetry(
        `${API_BASE_URL}/stats/dashboard`,
        {
          method: 'GET',
          headers: this.getHeaders(),
        }
      );
      return this.handleResponse(response);
    });
  }

  // ===================== PROFILE =====================
  async getUserProfile() {
    return this.getCachedData('userProfile', async () => {
      const response = await this.makeRequestWithRetry(
        `${API_BASE_URL}/user/profile`,
        {
          method: 'GET',
          headers: this.getHeaders(),
        }
      );
      return this.handleResponse(response);
    });
  }

  async updateUserProfile(profileData) {
    this.setLoading('updateProfile', true);
    try {
      const formData = new FormData();
      formData.append('full_name', profileData.full_name);

      const response = await this.makeRequestWithRetry(
        `${API_BASE_URL}/user/profile`,
        {
          method: 'PUT',
          headers: {
            Authorization: `Bearer ${this.token}`,
          },
          body: formData,
        }
      );

      this.cache.delete('userProfile');
      this.cacheExpiry.delete('userProfile');

      return this.handleResponse(response);
    } finally {
      this.setLoading('updateProfile', false);
    }
  }

  // ===================== DELETE & EXPORT =====================
  async deleteScan(scanId) {
    this.setLoading('deleteScan', true);
    try {
      const response = await this.makeRequestWithRetry(
        `${API_BASE_URL}/scan/${scanId}`,
        {
          method: 'DELETE',
          headers: this.getHeaders(),
        }
      );

      [...this.cache.keys()]
        .filter((key) => key.startsWith('scanHistory_'))
        .forEach((key) => {
          this.cache.delete(key);
          this.cacheExpiry.delete(key);
        });

      return this.handleResponse(response);
    } finally {
      this.setLoading('deleteScan', false);
    }
  }

  async exportScanHistory(format = 'json') {
    this.setLoading('export', true);
    try {
      const response = await this.makeRequestWithRetry(
        `${API_BASE_URL}/scan/export?format_type=${format}`,
        {
          method: 'GET',
          headers: this.getHeaders(),
        }
      );
      return this.handleResponse(response);
    } finally {
      this.setLoading('export', false);
    }
  }

  // ===================== HEALTH =====================
  async healthCheck() {
    const response = await fetch(`${API_BASE_URL}/health`);
    return this.handleResponse(response);
  }
}

/**
 * ✅ ESLint-safe export (no anonymous default export)
 */
const apiService = new APIService();
export default apiService;
