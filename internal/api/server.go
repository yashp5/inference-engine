package api

import "net/http"

func NewMux(h *Handler) *http.ServeMux {
	mux := http.NewServeMux()
	mux.HandleFunc("POST /v1/completions", h.Completions)
	mux.HandleFunc("GET /v1/engine/trace", h.Trace)
	mux.HandleFunc("GET /healthz", h.Healthz)
	mux.HandleFunc("GET /stats", h.Stats)
	if h.loadtest != nil {
		mux.HandleFunc("GET /v1/loadtest", h.LoadTestStatus)
		mux.HandleFunc("POST /v1/loadtest", h.LoadTestStart)
		mux.HandleFunc("DELETE /v1/loadtest", h.LoadTestStop)
		mux.HandleFunc("OPTIONS /v1/loadtest", h.LoadTestOptions)
	}
	return mux
}
