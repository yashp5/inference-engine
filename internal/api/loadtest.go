package api

import (
	"encoding/json"
	"errors"
	"net/http"

	"github.com/yashp5/inference-engine/internal/loadgen"
	"github.com/yashp5/inference-engine/internal/types"
)

// EnableLoadTest serves /v1/loadtest (-loadtest): the visualizer's live mode
// starts a closed-loop load test against this server and watches its trace.
func (h *Handler) EnableLoadTest(r *loadgen.Runner) {
	h.loadtest = r
}

// The page that starts a load test is the one reading the trace, so it gets
// the trace's CORS origin. A JSON POST is preflighted, hence OPTIONS.
func (h *Handler) loadTestCORS(w http.ResponseWriter) {
	if h.traceCORSOrigin == "" {
		return
	}
	w.Header().Set("Access-Control-Allow-Origin", h.traceCORSOrigin)
	w.Header().Set("Access-Control-Allow-Methods", "GET, POST, DELETE")
	w.Header().Set("Access-Control-Allow-Headers", "Content-Type")
}

func (h *Handler) LoadTestOptions(w http.ResponseWriter, r *http.Request) {
	h.loadTestCORS(w)
	w.WriteHeader(http.StatusNoContent)
}

func (h *Handler) LoadTestStatus(w http.ResponseWriter, r *http.Request) {
	h.loadTestCORS(w)
	writeJSON(w, http.StatusOK, h.loadtest.Status())
}

func (h *Handler) LoadTestStart(w http.ResponseWriter, r *http.Request) {
	h.loadTestCORS(w)
	var spec loadgen.Spec
	if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, 4096)).Decode(&spec); err != nil {
		writeJSON(w, http.StatusBadRequest, types.ErrorResponse{Error: "bad load test spec: " + err.Error()})
		return
	}
	status, err := h.loadtest.Start(spec)
	switch {
	case errors.Is(err, loadgen.ErrBusy):
		writeJSON(w, http.StatusConflict, types.ErrorResponse{Error: err.Error()})
	case err != nil:
		writeJSON(w, http.StatusBadRequest, types.ErrorResponse{Error: err.Error()})
	default:
		writeJSON(w, http.StatusAccepted, status)
	}
}

func (h *Handler) LoadTestStop(w http.ResponseWriter, r *http.Request) {
	h.loadTestCORS(w)
	h.loadtest.Stop()
	writeJSON(w, http.StatusOK, h.loadtest.Status())
}
